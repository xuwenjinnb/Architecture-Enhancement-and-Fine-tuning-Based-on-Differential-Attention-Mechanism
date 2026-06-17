#! -*- coding: utf-8 -*-
# bert/roberta/GuwenBert做Seq2Seq任务，采用UNILM方案
# 添加额外的原始Transformer层作为对照组
# 使用eval_with_original_transformer.py进行评估
from __future__ import print_function

# ==== 额外训练控制参数 ====
extra_training = False  # 设置为True则在已经训练完成的模型上继续训练
extra_epochs = 10       # 额外训练的轮数
extra_learning_rate = 5e-6  # 额外训练的学习率，设置为较低值防止过拟合
# ==========================

import glob
import pickle
import subprocess
import time
from builtins import open as myopen
import numpy as np
from bert4keras.backend import keras, K
from bert4keras.layers import Loss
from bert4keras.models import build_transformer_model
from bert4keras.tokenizers import Tokenizer, load_vocab
from bert4keras.optimizers import Adam
from bert4keras.snippets import sequence_padding, open
from bert4keras.snippets import DataGenerator, AutoRegressiveDecoder
from keras.models import Model
from keras.layers import Lambda, Dense, LayerNormalization, Dropout, MultiHeadAttention
from config import ROBERTA_DICT_PATH, ROBERTA_CHECKPOINT_PATH, ROBERTA_CONFIG_PATH, BERT_CONFIG_PATH,BERT_CHECKPOINT_PATH, BERT_DICT_PATH,\
    ANCIENT_TEST_PATH, MODERN_TEST_PATH, PREDICT_PATH, ANCIENT_TRAIN_PATH, MODERN_TRAIN_PATH, MAX_LEN,\
    GUWEN_CHECKPOINT_PATH, GUWEN_CONFIG_PATH, GUWEN_DICT_PATH, BEST_MODEL_PATH, Ancient2Modern, use_guwenbert,batch_size,steps_per_epoch,\
    epochs,use_bert
import config
import tensorflow as tf
import matplotlib.pyplot as plt
from keras import backend as K
import json
import os

# 控制是否使用原始Transformer层作为对照组
use_original_transformer = True  # 设为False则使用原始BERT模型

# 添加gelu激活函数
# 直接使用tf.keras中的gelu函数
from tensorflow.keras.activations import gelu

# bert配置
config_path = GUWEN_CONFIG_PATH if use_guwenbert else BERT_CONFIG_PATH
checkpoint_path = GUWEN_CHECKPOINT_PATH if use_guwenbert else BERT_CHECKPOINT_PATH
dict_path = GUWEN_DICT_PATH if use_guwenbert else BERT_DICT_PATH

# 修改模型保存路径
if BEST_MODEL_PATH.endswith('_diff.weights'):
    BEST_MODEL_PATH = BEST_MODEL_PATH.replace('_diff.weights', '_original_transformer.weights')
elif not BEST_MODEL_PATH.endswith('_original_transformer.weights'):
    BEST_MODEL_PATH = BEST_MODEL_PATH.replace('.weights', '_original_transformer.weights')

# 创建标准Transformer层
class OriginalTransformerLayer(keras.layers.Layer):
    """实现标准的Transformer Encoder层作为对照组
    """
    def __init__(self, 
                 d_model=768, 
                 num_heads=12, 
                 intermediate_size=3072,
                 dropout_rate=0.1, 
                 activation='gelu',
                 **kwargs):
        super(OriginalTransformerLayer, self).__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.intermediate_size = intermediate_size
        self.dropout_rate = dropout_rate
        self.activation = activation
        
        # 多头注意力层
        self.mha = MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=d_model // num_heads,
            dropout=dropout_rate,
            name='self_attention'
        )
        
        # 第一个LayerNorm
        self.layernorm1 = LayerNormalization(epsilon=1e-12, name='ln_1')
        
        # 第一个Dropout
        self.dropout1 = Dropout(dropout_rate)
        
        # 前馈网络第一层
        self.ffn_dense1 = Dense(
            intermediate_size, 
            activation=activation,
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            name='ffn_dense_1'
        )
        
        # 前馈网络第二层
        self.ffn_dense2 = Dense(
            d_model, 
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            name='ffn_dense_2'
        )
        
        # 第二个LayerNorm
        self.layernorm2 = LayerNormalization(epsilon=1e-12, name='ln_2')
        
        # 第二个Dropout
        self.dropout2 = Dropout(dropout_rate)
        
    def call(self, inputs, mask=None, training=None):
        # 多头自注意力处理
        # 先进行LayerNorm
        x_norm = self.layernorm1(inputs)
        
        # 应用多头注意力
        if mask is not None:
            attention_output = self.mha(
                query=x_norm, 
                key=x_norm, 
                value=x_norm, 
                attention_mask=mask,
                training=training
            )
        else:
            attention_output = self.mha(
                query=x_norm, 
                key=x_norm, 
                value=x_norm,
                training=training
            )
        
        # 应用Dropout并添加残差连接
        attention_output = self.dropout1(attention_output, training=training)
        attention_output = inputs + attention_output
        
        # 前馈网络处理
        # 先进行LayerNorm
        ffn_norm = self.layernorm2(attention_output)
        
        # 应用前馈网络
        ffn_output = self.ffn_dense1(ffn_norm)
        ffn_output = self.ffn_dense2(ffn_output)
        
        # 应用Dropout并添加残差连接
        ffn_output = self.dropout2(ffn_output, training=training)
        final_output = attention_output + ffn_output
        
        return final_output

# 加载并精简词表，建立分词器
token_dict, keep_tokens = load_vocab(
    dict_path=dict_path,
    simplified=True,
    startswith=['[PAD]', '[UNK]', '[CLS]', '[SEP]'],
)

# 创建tokenizer对象
tokenizer = Tokenizer(token_dict, do_lower_case=True)

# 打印词表信息但不修改keep_tokens
print(f"原始词表大小: {len(token_dict)}")
print(f"精简词表大小: {len(keep_tokens)}")
print(f"精简比例: {(1 - len(keep_tokens)/len(token_dict))*100:.2f}%")

# 验证一些关键token是否在精简词表中
special_tokens = ['[PAD]', '[UNK]', '[CLS]', '[SEP]'] 
for token in special_tokens:
    token_id = tokenizer.token_to_id(token)
    in_keep = token_id in keep_tokens
    print(f"特殊token '{token}' (id={token_id}) 在精简词表中: {in_keep}")

# 检查tokenizer对象的基本功能
test_text = "测试文本"
test_tokens = tokenizer.tokenize(test_text)
test_ids = tokenizer.tokens_to_ids(test_tokens)
print(f"测试文本: {test_text}")
print(f"分词结果: {test_tokens}")
print(f"ID结果: {test_ids}")
print(f"重新解码: {tokenizer.decode(test_ids)}")

# 加载训练数据
ancients = []
moderns = []

a_path = ANCIENT_TRAIN_PATH
m_path = MODERN_TRAIN_PATH

for line in open(a_path, 'r',encoding='utf-8'):
    ancients.append(line.strip('\n'))
for line in open(m_path, 'r',encoding='utf-8'):
    moderns.append(line.strip('\n'))
para = []

print('Ancient2Modern: ', Ancient2Modern)
if Ancient2Modern:
    for i in range(len(ancients)):
        para.append(ancients[i] + '\n' + moderns[i])
else:
    for i in range(len(ancients)):
        para.append(moderns[i] + '\n' + ancients[i])
print(f'训练数据大小{len(para)}\n样例:', para[0].replace('\n', '  |  '))


def execute(li):
    (status, output) = subprocess.getstatusoutput(li)
    print(status, output)


class data_generator(DataGenerator):
    """数据生成器
    """
    def __iter__(self, random=False):
        batch_token_ids, batch_segment_ids = [], []
        for is_end, txt in self.sample(random):
            text = txt
            text = text.split('\n')
            if len(text) == 2:
                src = text[0]
                tgt = text[1]
                token_ids, segment_ids = tokenizer.encode(
                    src, tgt, maxlen=MAX_LEN
                )
                batch_token_ids.append(token_ids)
                batch_segment_ids.append(segment_ids)
            if len(batch_token_ids) == self.batch_size or is_end:
                batch_token_ids = sequence_padding(batch_token_ids)
                batch_segment_ids = sequence_padding(batch_segment_ids)
                yield [batch_token_ids, batch_segment_ids], None
                batch_token_ids, batch_segment_ids = [], []


# 添加自定义的准确率指标
def accuracy_mask(y_true, y_pred, mask):
    """计算带mask的准确率
    """
    y_true = K.cast(y_true, 'int32')
    y_pred = K.cast(K.argmax(y_pred, axis=-1), 'int32')
    isequal = K.cast(K.equal(y_true, y_pred), K.floatx())
    return K.sum(isequal * mask) / (K.sum(mask) + K.epsilon())

class CrossEntropy(Loss):
    """交叉熵作为loss，并mask掉输入部分
    """
    def compute_loss(self, inputs, mask=None):
        y_true, y_mask, y_pred = inputs
        y_true = y_true[:, 1:]  # 目标token_ids
        y_mask = y_mask[:, 1:]  # segment_ids，刚好指示了要预测的部分
        y_pred = y_pred[:, :-1]  # 预测序列，错开一位
        
        # 计算accuracy并添加为指标
        acc = accuracy_mask(y_true, y_pred, y_mask)
        self.add_metric(acc, name='acc', aggregation='mean')
        
        # 计算损失
        loss = K.sparse_categorical_crossentropy(y_true, y_pred)
        loss = K.sum(loss * y_mask) / K.sum(y_mask)
        return loss


# 在模型构建前添加自定义层定义
class BiasLayer(keras.layers.Layer):
    """自定义Bias层，添加可训练的偏置项"""
    def __init__(self, output_dim, **kwargs):
        self.output_dim = output_dim
        super(BiasLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.bias = self.add_weight(
            name='bias',
            shape=(self.output_dim,),
            initializer='zeros',
            trainable=True
        )
        super(BiasLayer, self).build(input_shape)
    
    def call(self, x):
        return x + self.bias
    
    def compute_output_shape(self, input_shape):
        return input_shape

# 构建基础BERT模型
print("开始构建基础BERT模型...")

# 如果使用原始Transformer层，先构建不带输出头的模型
if use_original_transformer:
    # 先构建基础BERT层，不包括输出层
    bert_model = build_transformer_model(
        config_path,
        checkpoint_path,
        application='unilm',
        keep_tokens=keep_tokens,
        return_keras_model=False
    )
    
    # 获取最后一层输出
    last_layer_output = bert_model.model.get_layer('Transformer-11-FeedForward-Norm').output
    
    # 获取UNILM掩码
    try:
        attention_mask = bert_model.model.get_layer('Attention-UniLM-Mask').output
    except:
        attention_mask = bert_model.outputs.get('attention_mask', None)
    
    print("\n使用额外的标准Transformer层")
    # 添加标准Transformer层 - 直接连接到主干网络
    if attention_mask is not None:
        original_output = OriginalTransformerLayer(
            d_model=768,  # BERT的隐藏层大小
            num_heads=12,  # BERT的注意力头数
            intermediate_size=3072,  # 前馈网络大小
            dropout_rate=0.1  # 添加dropout防止过拟合
        )(inputs=last_layer_output, mask=attention_mask, training=None)
    else:
        original_output = OriginalTransformerLayer(
            d_model=768,
            num_heads=12,
            intermediate_size=3072,
            dropout_rate=0.1  # 添加dropout防止过拟合
        )(inputs=last_layer_output, training=None)
    
    # 使用与原始结构一致的MLM头
    # 1. Dense层
    mlm_dense = keras.layers.Dense(
        units=768,
        activation=gelu,
        kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
        name='MLM-Dense'
    )(original_output)
    
    # 2. LayerNormalization
    mlm_norm = keras.layers.LayerNormalization(name='MLM-Norm')(mlm_dense)
    
    # 3. 获取词嵌入矩阵
    token_embedding_layer = bert_model.model.get_layer('Embedding-Token')
    
    # 4. 使用嵌入层的权重进行预测（按照原结构）
    mlm_pred = keras.layers.Lambda(
        lambda x: K.dot(x, K.transpose(token_embedding_layer.embeddings)),
        name='MLM-Pred'
    )(mlm_norm)
    
    # 5. 添加偏置项
    mlm_bias = BiasLayer(
        output_dim=len(keep_tokens),
        name='MLM-Bias'
    )(mlm_pred)
    
    # 6. 添加激活函数
    mlm_activation = keras.layers.Activation('softmax', name='MLM-Activation')(mlm_bias)
    
    # 构建完整模型
    model = keras.models.Model(bert_model.model.inputs, mlm_activation)
    
else:
    # 直接使用bert4keras的标准模型构建
    model = build_transformer_model(
        config_path,
        checkpoint_path,
        application='unilm',
        keep_tokens=keep_tokens,
        with_mlm=True  # 启用MLM预测头
    )

print("基础BERT模型构建完成!")

# 获取词表大小并验证
model_vocab_size = len(keep_tokens)
print(f"模型词表大小: {model_vocab_size}")

# 验证模型结构
print("\n模型层级结构:")
for i, layer in enumerate(model.layers):
    if isinstance(layer, OriginalTransformerLayer):
        print(f"层 {i}: {layer.name} - 原始Transformer层")
    elif 'embedding' in layer.name.lower() or 'token' in layer.name.lower():
        try:
            shape = layer.output_shape
            print(f"层 {i}: {layer.name} - 输出形状: {shape}")
        except AttributeError:
            print(f"层 {i}: {layer.name} - 多输入节点层")
            inbound_nodes_count = len(getattr(layer, '_inbound_nodes', []))
            for node_idx in range(inbound_nodes_count):
                try:
                    shape = layer.get_output_shape_at(node_idx)
                    print(f"  - 节点 {node_idx} 输出形状: {shape}")
                except Exception as e:
                    print(f"  - 节点 {node_idx} 获取形状失败: {e}")
                    
# 获取词嵌入矩阵
embedding_layer = model.get_layer('Embedding-Token')
token_embeddings = embedding_layer.embeddings

# 确认词嵌入维度
print(f"词嵌入矩阵形状: {token_embeddings.shape}")

# 打印词表信息
print(f"使用词表信息:")
print(f" - 精简词表大小: {len(keep_tokens)}")
print(f" - 嵌入矩阵大小: {token_embeddings.shape[0]}")
print(f" - 维度匹配: {len(keep_tokens) <= token_embeddings.shape[0]}")

# 使用CrossEntropy层并编译模型
output = CrossEntropy(2)(model.inputs + model.outputs)
model = Model(model.inputs, output)

# 模型将在训练阶段进行编译
print("\n模型构建完成，使用CrossEntropy计算loss和accuracy")
model.summary()

# 打印原始Transformer层架构的代码
def print_original_transformer_architecture():
    """打印原始Transformer层的详细架构"""
    print("\n" + "="*80)
    print("原始Transformer层(OriginalTransformerLayer)详细架构")
    print("="*80)
    
    # 尝试从模型中找到原始Transformer层
    original_layer = None
    for layer in model.layers:
        if isinstance(layer, OriginalTransformerLayer):
            original_layer = layer
            break
    
    if original_layer is None:
        print("模型中没有找到原始Transformer层，请确认use_original_transformer设置为True")
        return
    
    # 打印原始Transformer层的基本信息
    print(f"层名称: {original_layer.name}")
    print(f"层类型: {type(original_layer).__name__}")
    print(f"层配置: d_model={original_layer.d_model}, num_heads={original_layer.num_heads}")
    
    # 打印原始Transformer层的子层信息
    print("\n原始Transformer层内部组件:")
    print("-"*50)
    
    # 检查是否有mha属性
    if hasattr(original_layer, 'mha'):
        mha = original_layer.mha
        print("\n1. 多头注意力层(MultiHeadAttention):")
        # 修复属性访问错误
        try:
            # 尝试不同的可能属性名
            if hasattr(mha, 'num_heads'):
                print(f"   - 头数量: {mha.num_heads}")
            elif hasattr(mha, '_num_heads'):
                print(f"   - 头数量: {mha._num_heads}")
            else:
                print(f"   - 头数量: 无法获取 (未找到num_heads属性)")
                
            if hasattr(mha, 'key_dim'):
                print(f"   - 键维度: {mha.key_dim}")
            else:
                print(f"   - 键维度: 无法获取 (未找到key_dim属性)")
        except Exception as e:
            print(f"   - 获取多头注意力层属性时出错: {e}")
        
        # 打印权重信息
        print("\n   注意力层权重:")
        total_params = sum([K.count_params(w) for w in mha.trainable_weights])
        print(f"   - 总参数量: {total_params:,}")
    
    # 打印其他组件
    print("\n2. 前馈网络(FFN):")
    if hasattr(original_layer, 'ffn_dense1') and hasattr(original_layer, 'ffn_dense2'):
        print(f"   - 第一层: 维度={original_layer.intermediate_size}, 激活函数={original_layer.activation}")
        ffn1_params = sum([K.count_params(w) for w in original_layer.ffn_dense1.trainable_weights])
        print(f"   - 第一层参数量: {ffn1_params:,}")
        
        print(f"   - 第二层: 维度={original_layer.d_model}")
        ffn2_params = sum([K.count_params(w) for w in original_layer.ffn_dense2.trainable_weights])
        print(f"   - 第二层参数量: {ffn2_params:,}")
    
    print("\n3. 其他组件:")
    for comp_name in ['layernorm1', 'layernorm2', 'dropout1', 'dropout2']:
        if hasattr(original_layer, comp_name):
            comp = getattr(original_layer, comp_name)
            print(f"   - {comp_name}: 类型={type(comp).__name__}")
    
    # 打印总参数量
    total_params = sum([K.count_params(w) for w in original_layer.trainable_weights])
    print(f"\n原始Transformer层总参数量: {total_params:,}")
    print("="*80)

# 如果使用原始Transformer层，打印其架构
if use_original_transformer:
    print_original_transformer_architecture()

print("\n" + "="*50)
print("模型配置信息:")
print(f"使用的预训练模型: {'GuwenBERT' if use_guwenbert else ('BERT' if use_bert else 'RoBERTa')}")
print(f"翻译方向: {'古文->现代文' if Ancient2Modern else '现代文->古文'}")
print(f"额外Transformer层: {'启用' if use_original_transformer else '禁用'}")
print(f"Batch Size: {batch_size}")
print(f"每轮步数: {steps_per_epoch}")
print(f"训练轮数: {epochs}")
print(f"最佳模型保存路径: {BEST_MODEL_PATH}")
print("="*50 + "\n")

# 添加训练状态管理函数
def save_training_state(epoch, batch, stage):
    """保存训练状态到JSON文件"""
    training_state = {
        'epoch': epoch,
        'batch': batch,
        'stage': stage
    }
    with open('training_state_original_transformer.json', 'w', encoding='utf-8') as f:
        json.dump(training_state, f)

def load_training_state():
    """加载训练状态"""
    try:
        with open('training_state_original_transformer.json', 'r', encoding='utf-8') as f:
            training_state = json.load(f)
        print(f"加载训练状态: 轮次={training_state['epoch']}, 阶段={training_state['stage']}")
        return training_state
    except FileNotFoundError:
        # 如果文件不存在，尝试从最佳模型推断
        if os.path.exists(BEST_MODEL_PATH):
            print(f"未找到状态文件，但检测到权重文件，将尝试从头训练第二阶段")
            return {'epoch': 3, 'batch': 0, 'stage': 2}
        else:
            print("未找到状态文件，将从头开始训练")
            return {'epoch': 0, 'batch': 0, 'stage': 1}

# 添加恢复训练标志
resume_training = True  # 设置为True则尝试恢复之前的训练

class AutoTitle(AutoRegressiveDecoder):
    """seq2seq解码器
    """
    @AutoRegressiveDecoder.wraps(default_rtype='probas')
    def predict(self, inputs, output_ids, states):
        token_ids, segment_ids = inputs
        token_ids = np.concatenate([token_ids, output_ids], 1)
        segment_ids = np.concatenate([segment_ids, np.ones_like(output_ids)], 1)
        return model.predict([token_ids, segment_ids])[:, -1]

    def generate(self, text, topk=4, temperature=1.0):
        max_c_len = MAX_LEN - self.maxlen
        token_ids, segment_ids = tokenizer.encode(text, maxlen=max_c_len)
        output_ids = self.beam_search([token_ids, segment_ids], topk)
        return tokenizer.decode(output_ids)

# 初始化AutoTitle实例
autotitle = AutoTitle(start_id=None, end_id=tokenizer._token_end_id, maxlen=64)

# 在autotitle初始化之后执行测试，验证模型基本功能
def test_model_prediction():
    """测试模型是否能够正常运行预测过程"""
    print("\n" + "="*50)
    print("开始测试模型预测功能...")
    try:
        # 创建一个简单的测试输入
        test_text = "测试文本"
        token_ids, segment_ids = tokenizer.encode(test_text)
        
        # 创建批次
        token_ids = np.array([token_ids])
        segment_ids = np.array([segment_ids])
        
        # 打印测试输入信息
        print(f"测试输入: '{test_text}'")
        print(f"token_ids形状: {token_ids.shape}")
        
        # 尝试生成文本
        generated = autotitle.generate(test_text)
        print(f"生成结果: '{generated}'")
        
        print("模型测试通过！可以开始训练。")
        print("="*50 + "\n")
        return True
    except Exception as e:
        print(f"模型测试失败! 错误信息: {e}")
        import traceback
        traceback.print_exc()
        print("="*50 + "\n")
        return False

# 执行模型测试
model_test_passed = test_model_prediction()

class Evaluator(keras.callbacks.Callback):
    def __init__(self):
        self.lowest = 1e105
        # 记录loss和accuracy
        self.losses = []
        self.accuracies = []
        # 测试用例，使用现代文而非古文
        self.test_examples = [
            u'我不知道有多少人会在月光下回家',
            u'春天到了，百花盛开，鸟儿在绿树红花间鸣叫',
            u'桃花盛开的季节，小溪流水清澈，鱼儿肥美'
        ]

    def on_epoch_end(self, epoch, logs=None):
        # 保存最优模型（基于loss）
        if logs['loss'] <= self.lowest:
            self.lowest = logs['loss']
            model.save_weights(BEST_MODEL_PATH)
            print(f"\n保存新的最佳模型，loss = {logs['loss']:.4f}")
        
        # 记录损失和准确率
        self.losses.append(logs['loss'])
        if 'acc' in logs:
            self.accuracies.append(logs['acc'])
        
        # 在每个epoch结束时生成翻译示例
        print(f"\nEpoch {epoch+1} 结束，翻译效果评估:")
        print("-" * 50)
        for example in self.test_examples:
            try:
                result = autotitle.generate(example, topk=1, temperature=0.7)
                print(f"输入: {example}")
                print(f"生成: {result}")
                print("-" * 50)
            except Exception as e:
                print(f"生成示例时出错: {e}")
                continue

# 分阶段训练策略 - 使用与差分注意力模型相同的策略
if __name__ == '__main__':
    # 修改名称以区分
    loss_history = []
    acc_history = []
    evaluator = Evaluator()
    
    # 添加早停回调，避免过拟合
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='loss', 
        patience=3,  # 3轮没有改善就停止
        min_delta=0.01,  # 至少需要0.01的改善
        verbose=1,
        restore_best_weights=True  # 恢复最佳权重
    )
    
    # 添加学习率调度器，替代固定衰减率
    lr_scheduler = keras.callbacks.ReduceLROnPlateau(
        monitor='loss',
        factor=0.5,     # 每次降低为原来的一半
        patience=2,     # 2轮没有改善就降低学习率
        min_lr=1e-7,    # 学习率下限
        verbose=1       # 打印学习率变化
    )
    
    # 添加训练结束时的回调，保存训练状态
    class SaveStateCallback(keras.callbacks.Callback):
        def __init__(self, stage=1):
            super(SaveStateCallback, self).__init__()
            self.stage = stage
            
        def on_epoch_end(self, epoch, logs=None):
            save_training_state(epoch + 1, 0, self.stage)
            
        def on_train_end(self, logs=None):
            print("训练完成，状态已保存")
    
    # 创建回调列表
    state_saver = SaveStateCallback(stage=1)
    callbacks = [evaluator, early_stopping, lr_scheduler, state_saver]
    
    train_generator = data_generator(para, batch_size)
    
    # 如果恢复训练，加载训练状态和模型权重
    training_state = {'epoch': 0, 'batch': 0, 'stage': 1}
    if resume_training:
        training_state = load_training_state()
        
        # 如果有保存的模型，尝试加载
        if training_state['epoch'] > 0:
            try:
                print(f"尝试加载权重: {BEST_MODEL_PATH}")
                model.load_weights(BEST_MODEL_PATH)
                print("模型权重加载成功，将从上次训练的地方继续")
            except Exception as e:
                print(f"加载权重失败: {e}，将从头开始训练")
                training_state = {'epoch': 0, 'batch': 0, 'stage': 1}
    
    # 显示初始翻译效果
    print("\n训练前的初始翻译效果:")
    print("-" * 50)
    for example in evaluator.test_examples:
        try:
            result = autotitle.generate(example, topk=1, temperature=0.7)
            print(f"输入: {example}")
            print(f"生成: {result}")
            print("-" * 50)
        except Exception as e:
            print(f"生成示例时出错: {e}")
            continue
    
    # 分阶段训练策略，与差分注意力模型相同
    if use_original_transformer:
        # 如果是第一阶段或者从头开始
        if training_state['stage'] == 1 and training_state['epoch'] < 3:
            print("\n===== 阶段1: 冻结Transformer层，只训练额外的标准Transformer层和MLM头 =====")
            # 冻结所有基础Transformer层
            frozen_layers = []
            
            for layer in model.layers:
                if ('transformer' in layer.name.lower() or 'embed' in layer.name.lower()) and hasattr(layer, 'trainable'):
                    if not isinstance(layer, OriginalTransformerLayer):  # 不冻结我们添加的Transformer层
                        layer.trainable = False
                        frozen_layers.append(layer.name)
                        print(f"冻结层: {layer.name}")
            
            print(f"\n已冻结{len(frozen_layers)}个层")
            
            # 使用Adam优化器，添加梯度裁剪
            optimizer = Adam(
                learning_rate=1e-5,
                clipnorm=1.0,  # 添加梯度裁剪，防止梯度爆炸
                clipvalue=0.5  # 限制梯度值范围
            )
            
            # 编译模型
            model.compile(optimizer=optimizer)
            
            # 更新回调中的阶段
            state_saver.stage = 1
            
            # 训练前3轮，或者从指定的轮次继续
            initial_epoch = max(0, training_state['epoch'])
            remaining_epochs = 3 - initial_epoch
            
            if remaining_epochs > 0:
                model.fit_generator(
                    train_generator.forfit(),
                    steps_per_epoch=steps_per_epoch,
                    epochs=3,  # 第一阶段总共3轮
                    callbacks=callbacks,
                    initial_epoch=initial_epoch  # 从哪个轮次开始
                )
        
        # 如果是第二阶段或者第一阶段已完成
        if training_state['stage'] == 2 or training_state['epoch'] >= 3:
            print("\n===== 阶段2: 解冻所有层，低学习率微调整个模型 =====")
            # 解冻所有层
            for layer in model.layers:
                if hasattr(layer, 'trainable'):
                    layer.trainable = True
            
            print("\n所有层已解冻，开始微调整个模型")
            
            # 使用更小的学习率
            optimizer = Adam(
                learning_rate=5e-6,  # 使用非常小的学习率进行微调
                clipnorm=1.0,        # 保留梯度裁剪
                clipvalue=0.5        # 保留梯度值限制
            )
            
            # 重新编译模型
            model.compile(optimizer=optimizer)
            
            # 更新回调中的阶段
            state_saver.stage = 2
            
            # 计算从哪个轮次开始
            if training_state['stage'] == 1:
                # 如果是刚从第一阶段完成，从第4轮开始
                initial_epoch = 3
            else:
                # 如果是恢复第二阶段的训练，从记录的轮次开始
                initial_epoch = max(3, training_state['epoch'])
            
            # 继续训练剩余轮数
            model.fit_generator(
                train_generator.forfit(),
                steps_per_epoch=steps_per_epoch,
                epochs=epochs,  # 总轮数
                callbacks=callbacks,
                initial_epoch=initial_epoch  # 从第4轮或记录的轮次开始
            )
    else:
        # 如果不使用额外的Transformer层，直接训练所有轮次
        optimizer = Adam(
            learning_rate=1e-5,
            clipnorm=1.0,
            clipvalue=0.5
        )
        model.compile(optimizer=optimizer)
        
        # 从记录的轮次继续训练
        initial_epoch = max(0, training_state['epoch']) if resume_training else 0
        
        model.fit_generator(
            train_generator.forfit(),
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            callbacks=callbacks,
            initial_epoch=initial_epoch  # 从哪个轮次开始
        )
        
    # 最终评估
    print("\n训练完成！最终翻译效果评估:")
    model.load_weights(BEST_MODEL_PATH)  # 加载最佳模型
    print("-" * 50)
    
    for example in evaluator.test_examples:
        try:
            result = autotitle.generate(example, topk=1, temperature=0.7)
            print(f"输入: {example}")
            print(f"生成: {result}")
            print("-" * 50)
        except Exception as e:
            print(f"生成示例时出错: {e}")
            continue
    
    print("训练完成！最佳模型已保存到", BEST_MODEL_PATH)

else:
    # 如果是作为模块导入而非直接运行，则直接加载最佳模型
    model.load_weights(BEST_MODEL_PATH)

# 添加一个函数用于打印模型的所有指标
def print_model_metrics():
    print("\n模型指标:")
    metrics_names = model.metrics_names
    print(f"指标名称: {metrics_names}")
    
    try:
        # 尝试输出指标函数
        for i, metric in enumerate(model.metrics):
            print(f"指标 {i}: {metric.name} - {type(metric)}")
    except Exception as e:
        print(f"获取指标信息时出错: {e}")
    
    print("-" * 30)

# 打印模型指标信息
print_model_metrics() 

# 额外训练逻辑 - 在已有模型上继续训练额外的轮数
if __name__ == '__main__' and extra_training:
    print("\n" + "="*60)
    print("===== 额外训练阶段: 在已有模型基础上继续训练 =====")
    print("="*60)
    
    # 尝试加载最佳模型
    try:
        print(f"加载最佳模型: {BEST_MODEL_PATH}")
        model.load_weights(BEST_MODEL_PATH)
        print("模型权重加载成功，准备额外训练")
    except Exception as e:
        print(f"加载最佳模型失败: {e}")
        print("将使用当前模型权重继续训练")
    
    # 确保所有层都已解冻
    unfrozen_count = 0
    for layer in model.layers:
        if hasattr(layer, 'trainable'):
            layer.trainable = True
            unfrozen_count += 1
    print(f"确认所有{unfrozen_count}个可训练层已解冻")
    
    # 使用更低的学习率
    optimizer = Adam(
        learning_rate=extra_learning_rate,  # 使用极小的学习率进行微调
        clipnorm=1.0,  # 保留梯度裁剪
        clipvalue=0.5  # 保留梯度值限制
    )
    
    # 重新编译模型
    model.compile(optimizer=optimizer)
    
    # 计算额外训练的轮数和起始轮数
    # 假设已经完成了前面的训练，则从epochs开始
    total_previous_epochs = epochs
    final_epochs = total_previous_epochs + extra_epochs
    
    print(f"额外训练{extra_epochs}轮，学习率为{extra_learning_rate}")
    print(f"从第{total_previous_epochs+1}轮开始，到第{final_epochs}轮结束")
    
    # 创建额外训练专用评估器
    extra_evaluator = Evaluator()
    
    # 创建额外训练专用回调
    class ExtraStateCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            current_epoch = epoch + total_previous_epochs + 1
            save_training_state(current_epoch, 0, 3)  # 标记为第3阶段
            print(f"额外训练：第{epoch+1}/{extra_epochs}轮完成，总第{current_epoch}轮")
    
    extra_callbacks = [
        extra_evaluator,  # 使用新的评估器
        ExtraStateCallback(),  # 记录额外训练状态
        keras.callbacks.ReduceLROnPlateau(
            monitor='loss',
            factor=0.5,
            patience=2,
            min_lr=1e-8,
            verbose=1
        )
    ]
    
    # 进行额外训练
    model.fit_generator(
        train_generator.forfit(),
        steps_per_epoch=steps_per_epoch,
        epochs=final_epochs,
        callbacks=extra_callbacks,
        initial_epoch=total_previous_epochs  # 从之前训练的最后一轮开始
    )
    
    print(f"\n额外训练完成！最终模型已保存到 {BEST_MODEL_PATH}")
    
    # 最终评估
    print("\n额外训练后的最终翻译效果评估:")
    model.load_weights(BEST_MODEL_PATH)  # 加载最佳模型
    print("-" * 50)
    
    for example in extra_evaluator.test_examples:
        try:
            result = autotitle.generate(example, topk=1, temperature=0.7)
            print(f"输入: {example}")
            print(f"生成: {result}")
            print("-" * 50)
        except Exception as e:
            print(f"生成示例时出错: {e}")
            continue 