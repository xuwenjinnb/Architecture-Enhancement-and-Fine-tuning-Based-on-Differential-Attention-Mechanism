#! -*- coding: utf-8 -*-
# bert/roberta/GuwenBert做Seq2Seq任务，采用UNILM方案
# 加入差分注意力机制
#使用eval_with_diff.py进行评估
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
from keras.layers import Lambda, Dense
from config import ROBERTA_DICT_PATH, ROBERTA_CHECKPOINT_PATH, ROBERTA_CONFIG_PATH, BERT_CONFIG_PATH,BERT_CHECKPOINT_PATH, BERT_DICT_PATH,\
    ANCIENT_TEST_PATH, MODERN_TEST_PATH, PREDICT_PATH, ANCIENT_TRAIN_PATH, MODERN_TRAIN_PATH, MAX_LEN,\
    GUWEN_CHECKPOINT_PATH, GUWEN_CONFIG_PATH, GUWEN_DICT_PATH, BEST_MODEL_PATH, Ancient2Modern, use_guwenbert,batch_size,steps_per_epoch,\
    epochs,use_bert
import config
import tensorflow as tf
import matplotlib.pyplot as plt
from keras import backend as K
import json

# 配置GPU设置 - 必须在其他代码之前
print("配置GPU设置...")
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        # 启用内存增长，防止TensorFlow占用所有GPU内存
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"已检测到{len(gpus)}个GPU设备，已启用内存增长")
        
        # 设置GPU可见性
        tf.config.experimental.set_visible_devices(gpus[0], 'GPU')
        print(f"已设置使用GPU: {gpus[0]}")
        
        # 验证GPU是否正在使用
        with tf.device('/GPU:0'):
            test_tensor = tf.constant([1.0, 2.0, 3.0])
            print(f"GPU测试成功，测试张量设备: {test_tensor.device}")
            
    except RuntimeError as e:
        print(f"GPU配置错误: {e}")
else:
    print("警告: 未检测到GPU设备，将使用CPU训练")

# 确保TensorFlow使用GPU（如果可用）
logical_gpus = tf.config.experimental.list_logical_devices('GPU')
print(f"逻辑GPU设备数量: {len(logical_gpus)}")

# 导入差分注意力模块
from diff_attention_tf import DiffTransformerLayer

# 控制是否使用差分注意力机制的开关
use_diff_attention = True  # 设为False则使用原始BERT模型

# 添加gelu激活函数
# 直接使用tf.keras中的gelu函数
from tensorflow.keras.activations import gelu

# bert配置
config_path = GUWEN_CONFIG_PATH if use_guwenbert else BERT_CONFIG_PATH
checkpoint_path = GUWEN_CHECKPOINT_PATH if use_guwenbert else BERT_CHECKPOINT_PATH
dict_path = GUWEN_DICT_PATH if use_guwenbert else BERT_DICT_PATH

# 根据是否使用差分注意力修改模型保存路径
if use_diff_attention:
    if not BEST_MODEL_PATH.endswith('_diff.weights'):
        BEST_MODEL_PATH = BEST_MODEL_PATH.replace('.weights', '_diff.weights')
else:
    if BEST_MODEL_PATH.endswith('_diff.weights'):
        BEST_MODEL_PATH = BEST_MODEL_PATH.replace('_diff.weights', '.weights')
    elif not BEST_MODEL_PATH.endswith('_base.weights'):
        BEST_MODEL_PATH = BEST_MODEL_PATH.replace('.weights', '_base.weights')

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

ancients = []
moderns = []

a_path = ANCIENT_TRAIN_PATH
m_path = MODERN_TRAIN_PATH

# print(a_path,m_path)
for line in open(a_path, 'r',encoding='utf-8'):
    # print(line)  # 对每一行进行操作即可
    ancients.append(line.strip('\n'))
for line in open(m_path, 'r',encoding='utf-8'):
    # print(line)  # 对每一行进行操作即可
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

# 确保模型在GPU上构建
device_name = '/GPU:0' if logical_gpus else '/CPU:0'
print(f"在设备 {device_name} 上构建模型")

# 如果使用差分注意力，先构建不带输出头的模型
if use_diff_attention:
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
    
    print("\n使用差分注意力机制")
    # 添加差分注意力层 - 直接连接到主干网络
    if attention_mask is not None:
        diff_output = DiffTransformerLayer(
            d_model=768,  # BERT的隐藏层大小
            num_heads=12,  # BERT的注意力头数
            lambda_init=0.3,  # 差分注意力的lambda初始值
            dropout_rate=0.1  # 添加dropout防止过拟合
        )(x=last_layer_output, mask=attention_mask, training=None)
    else:
        diff_output = DiffTransformerLayer(
            d_model=768,
            num_heads=12,
            lambda_init=0.3,
            dropout_rate=0.1  # 添加dropout防止过拟合
        )(x=last_layer_output, training=None)
    
    # 移除多余的dropout层 - 差分注意力层内部已经有dropout
    # diff_output = keras.layers.Dropout(0.1)(diff_output)
    
    # 改为使用与原始结构一致的MLM头
    # 1. Dense层
    mlm_dense = keras.layers.Dense(
        units=768,
        activation=gelu,
        kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
        name='MLM-Dense'
    )(diff_output)
    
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
    if 'embedding' in layer.name.lower() or 'token' in layer.name.lower():
        try:
            # 直接访问output_shape可能会失败，如果层有多个输入节点
            shape = layer.output_shape
            print(f"层 {i}: {layer.name} - 输出形状: {shape}")
        except AttributeError:
            # 如果层有多个输入节点，使用get_output_shape_at()方法
            print(f"层 {i}: {layer.name} - 多输入节点层")
            # 尝试获取该层所有节点的输出形状
            inbound_nodes_count = len(getattr(layer, '_inbound_nodes', []))
            for node_idx in range(inbound_nodes_count):
                try:
                    shape = layer.get_output_shape_at(node_idx)
                    print(f"  - 节点 {node_idx} 输出形状: {shape}")
                except Exception as e:
                    print(f"  - 节点 {node_idx} 获取形状失败: {e}")
                    
# 获取BERT模型的输出
last_layer_output = model.get_layer('Transformer-11-FeedForward-Norm').output

# 尝试不同方式获取UNILM掩码
# 首先尝试通过层名获取
try:
    attention_mask = model.get_layer('Attention-UniLM-Mask').output
except:
    # 尝试从model的outputs中获取
    if 'attention_mask' in model.outputs:
        attention_mask = model.outputs['attention_mask']
    else:
        # 遍历所有层，查找包含'mask'或'attention'的层
        found = False
        for layer in model.layers:
            if 'mask' in layer.name.lower() or 'attention' in layer.name.lower():
                if hasattr(layer, 'output') and layer.output is not None:
                    attention_mask = layer.output
                    found = True
                    break
        if not found:
            attention_mask = None

# 打印掩码信息
if attention_mask is not None:
    try:
        # 可以在调试时取消注释这些行
        # print("UNILM掩码形状:", K.int_shape(attention_mask))
        # print("UNILM掩码类型:", attention_mask.dtype)
        pass
    except:
        pass
else:
    pass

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

# 添加显示差分注意力层架构的代码
def print_diff_attention_architecture():
    """打印差分注意力层的详细架构"""
    print("\n" + "="*80)
    print("差分注意力层(DiffTransformerLayer)详细架构")
    print("="*80)
    
    # 尝试从模型中找到差分注意力层
    diff_layer = None
    for layer in model.layers:
        if isinstance(layer, DiffTransformerLayer) or 'diff_transformer_layer' in layer.name:
            diff_layer = layer
            break
    
    if diff_layer is None:
        print("模型中没有找到差分注意力层，请确认use_diff_attention设置为True")
        return
    
    # 打印差分注意力层的基本信息
    print(f"层名称: {diff_layer.name}")
    print(f"层类型: {type(diff_layer).__name__}")
    print(f"层配置: d_model={diff_layer.d_model}, num_heads={diff_layer.num_heads}, lambda_init={diff_layer.lambda_init}")
    
    # 打印差分注意力层的子层信息
    print("\n差分注意力层内部组件:")
    print("-"*50)
    
    # 检查是否有diff_attention属性
    if hasattr(diff_layer, 'diff_attention'):
        diff_attention = diff_layer.diff_attention
        print("\n1. DiffMultiHeadAttention:")
        print(f"   - 头数量: {diff_attention.head_num}")
        print(f"   - 头维度: {diff_attention.head_size}")
        print(f"   - 输出维度: {diff_attention.output_dim}")
        print(f"   - lambda初始值: {diff_attention.lambda_init}")
        
        # 打印权重信息
        print("\n   投影矩阵:")
        for weight_name in ['WQ1', 'WK1', 'WQ2', 'WK2', 'WV', 'WO']:
            if hasattr(diff_attention, weight_name):
                weight = getattr(diff_attention, weight_name)
                print(f"   - {weight_name}: 形状={K.int_shape(weight)}, 参数量={K.count_params(weight)}")
        
        print("\n   Lambda参数:")
        for weight_name in ['lambda_q1', 'lambda_k1', 'lambda_q2', 'lambda_k2']:
            if hasattr(diff_attention, weight_name):
                weight = getattr(diff_attention, weight_name)
                print(f"   - {weight_name}: 形状={K.int_shape(weight)}, 参数量={K.count_params(weight)}")
    
    # 打印其他组件
    print("\n2. 前馈网络(FFN):")
    if hasattr(diff_layer, 'ffn'):
        ffn = diff_layer.ffn
        print(f"   - 类型: {type(ffn).__name__}")
        total_params = sum([K.count_params(w) for w in ffn.trainable_weights])
        print(f"   - 参数量: {total_params}")
        print("   - 层结构:")
        for i, layer in enumerate(ffn.layers):
            print(f"     层{i}: {layer.name}, 类型={type(layer).__name__}")
    
    print("\n3. 其他组件:")
    for comp_name in ['layernorm1', 'layernorm2', 'dropout1', 'dropout2']:
        if hasattr(diff_layer, comp_name):
            comp = getattr(diff_layer, comp_name)
            print(f"   - {comp_name}: 类型={type(comp).__name__}")
    
    # 打印总参数量
    total_params = sum([K.count_params(w) for w in diff_layer.trainable_weights])
    print(f"\n差分注意力层总参数量: {total_params:,}")
    print("="*80)


# 创建一个展示差分注意力架构的专门函数
def create_diff_attention_test_models():
    """创建并显示差分注意力层和DiffMultiHeadAttention层的测试模型架构"""
    print("\n" + "="*80)
    print("创建测试模型以显示差分注意力架构")
    print("="*80)
    
    if not use_diff_attention:
        print("差分注意力未启用，跳过测试模型创建")
        return
    
    try:
        # 1. 创建DiffMultiHeadAttention测试模型
        print("\n" + "-"*70)
        print("1. DiffMultiHeadAttention测试模型 (QK双重投影机制)")
        print("-"*70)
        
        # 创建输入层
        seq_len = 16
        d_model = 768
        head_num = 12
        head_size = d_model // head_num
        
        q_input = keras.layers.Input(shape=(seq_len, d_model), name="query_input")
        k_input = keras.layers.Input(shape=(seq_len, d_model), name="key_input")
        v_input = keras.layers.Input(shape=(seq_len, d_model), name="value_input")
        mask_input = keras.layers.Input(shape=(1, seq_len, seq_len), name="mask_input")
        
        # 创建DiffMultiHeadAttention层
        from diff_attention_tf import DiffMultiHeadAttention
        diff_mha = DiffMultiHeadAttention(
            head_num=head_num,
            head_size=head_size,
            lambda_init=0.3,
            name="test_diff_mha"
        )
        
        # 应用层
        mha_output = diff_mha([q_input, k_input, v_input, mask_input])
        
        # 创建测试模型
        mha_test_model = keras.models.Model(
            inputs=[q_input, k_input, v_input, mask_input],
            outputs=mha_output,
            name="DiffMultiHeadAttention_TestModel"
        )
        
        # 打印模型摘要
        print("\nDiffMultiHeadAttention测试模型摘要:")
        mha_test_model.summary()
        
        # 打印QK双重投影详情
        print("\nQK双重投影机制详情:")
        print("这个模型中包含以下QK投影矩阵:")
        diff_mha.build([(None, seq_len, d_model)] * 4)  # 确保权重已初始化
        
        for weight_name in ['WQ1', 'WK1', 'WQ2', 'WK2', 'WV']:
            if hasattr(diff_mha, weight_name):
                weight = getattr(diff_mha, weight_name)
                shape = K.int_shape(weight)
                params = K.count_params(weight)
                print(f" - {weight_name}: 形状={shape}, 参数量={params:,}")
                if weight_name in ['WQ1', 'WQ2']:
                    print(f"   用途: 将输入序列投影到查询空间，用于计算注意力分数")
                elif weight_name in ['WK1', 'WK2']:
                    print(f"   用途: 将输入序列投影到键空间，用于计算注意力分数")
        
        print("\n双重QK投影的工作原理:")
        print(" 1. 输入(Q)经过WQ1和WQ2投影为q1和q2")
        print(" 2. 输入(K)经过WK1和WK2投影为k1和k2")
        print(" 3. 计算两个注意力分数: a1 = softmax(q1·k1^T/sqrt(dk)), a2 = softmax(q2·k2^T/sqrt(dk))")
        print(" 4. 使用动态学习的lambda计算差分注意力: a = a1 - lambda * a2")
        print(" 5. 差分注意力应用于值向量: o = a·v")
        
        # 2. 创建DiffTransformerLayer测试模型
        print("\n" + "-"*70)
        print("2. DiffTransformerLayer测试模型")
        print("-"*70)
        
        input_layer = keras.layers.Input(shape=(seq_len, d_model), name="transformer_input")
        mask_layer = keras.layers.Input(shape=(1, seq_len, seq_len), name="transformer_mask")
        
        # 创建DiffTransformerLayer层
        diff_transformer = DiffTransformerLayer(
            d_model=d_model,
            num_heads=head_num,
            lambda_init=0.3,
            dropout_rate=0.1,
            name="test_diff_transformer"
        )
        
        # 应用层
        transformer_output = diff_transformer(input_layer, mask=mask_layer)
        
        # 创建测试模型
        transformer_test_model = keras.models.Model(
            inputs=[input_layer, mask_layer],
            outputs=transformer_output,
            name="DiffTransformerLayer_TestModel"
        )
        
        # 打印模型摘要
        print("\nDiffTransformerLayer测试模型摘要:")
        transformer_test_model.summary()
        
        print("\n差分Transformer层架构:")
        print(" 1. LayerNorm1 -> DiffMultiHeadAttention -> Dropout -> 残差连接")
        print(" 2. LayerNorm2 -> FFN(Dense->Dropout->Dense) -> Dropout -> 残差连接")
        
        # 统计两个测试模型的参数量
        mha_params = sum([K.count_params(w) for w in mha_test_model.trainable_weights])
        transformer_params = sum([K.count_params(w) for w in transformer_test_model.trainable_weights])
        
        print("\n参数统计:")
        print(f" - DiffMultiHeadAttention参数量: {mha_params:,}")
        print(f" - DiffTransformerLayer参数量: {transformer_params:,}")
    
    except Exception as e:
        print(f"创建测试模型失败: {e}")
        import traceback
        traceback.print_exc()


# 执行差分注意力层分析
if use_diff_attention:
    print_diff_attention_architecture()
    create_diff_attention_test_models()
else:
    print("\n差分注意力未启用，跳过架构分析")

# 计算模型参数量
def count_params(model):
    total_params = sum([K.count_params(w) for w in model.trainable_weights])
    return total_params

print("\n模型参数量统计:")
print(f"模型总参数量: {count_params(model):,}")

# 尝试获取嵌入层的参数量
try:
    embed_layer = model.get_layer('Embedding-Token')
    embed_params = K.count_params(embed_layer.embeddings)
    print(f"词嵌入层参数量占比: {embed_params / count_params(model) * 100:.2f}%")
except:
    print("无法获取词嵌入层参数量")

print("\n" + "="*50)
print("模型配置信息:")
print(f"使用的预训练模型: {'GuwenBERT' if use_guwenbert else ('BERT' if use_bert else 'RoBERTa')}")
print(f"翻译方向: {'古文->现代文' if Ancient2Modern else '现代文->古文'}")
print(f"差分注意力层: {'启用 (lambda_init=0.3)' if use_diff_attention else '禁用'}")
print(f"Batch Size: {batch_size}")
print(f"每轮步数: {steps_per_epoch}")
print(f"训练轮数: {epochs}")
print(f"最佳模型保存路径: {BEST_MODEL_PATH}")
print("="*50 + "\n")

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
                result = autotitle.generate(example, topk=1, temperature=0.7)  # 更稳定的生成参数
                print(f"输入: {example}")
                print(f"生成: {result}")
                print("-" * 50)
            except Exception as e:
                print(f"生成示例时出错: {e}")
                continue
        

# 添加恢复训练的参数
resume_training = True  # 设置为True则从上次训练的地方继续，False则重新开始

# 记录最后一次训练的信息到文件
def save_training_state(epoch, batch=0, stage=1):
    """保存训练状态到文件，方便恢复训练
    
    Args:
        epoch: 当前训练的轮次
        batch: 当前的批次（如果有记录）
        stage: 训练阶段（1表示第一阶段，2表示第二阶段）
    """
    import json
    with open('training_state.json', 'w') as f:
        json.dump({
            'epoch': epoch,
            'batch': batch,
            'stage': stage,
            'timestamp': time.time()
        }, f)
    print(f"训练状态已保存: 阶段{stage}, 轮次{epoch}, 批次{batch}")

# 加载训练状态
def load_training_state():
    """从文件加载训练状态，或从模型权重推断训练状态
    
    如果训练状态文件不存在，但模型权重文件存在，会自动推断训练状态
    
    Returns:
        dict: 包含epoch、batch、stage等信息的字典
    """
    import json
    import os
    
    # 首先尝试加载训练状态文件
    if os.path.exists('training_state.json'):
        try:
            with open('training_state.json', 'r') as f:
                state = json.load(f)
            print(f"加载训练状态: 阶段{state['stage']}, 轮次{state['epoch']}, 批次{state['batch']}")
            return state
        except Exception as e:
            print(f"加载训练状态文件失败: {e}")
            # 如果加载失败，继续检查模型权重
    
    # 检查模型权重文件是否存在
    weight_files_exist = os.path.exists(BEST_MODEL_PATH + '.index') or os.path.exists(BEST_MODEL_PATH)
    if weight_files_exist:
        print(f"发现模型权重文件: {BEST_MODEL_PATH}")
        print("根据权重文件推断训练状态...")
        
        # 推断训练状态：假设已完成第一阶段，从第二阶段开始
        inferred_state = {
            'epoch': 3,  # 设置为第一阶段结束后的epoch
            'batch': 0,
            'stage': 2,  # 设置为第二阶段
            'timestamp': time.time()
        }
        
        print(f"已推断训练状态: 阶段{inferred_state['stage']}, 轮次{inferred_state['epoch']}")
        print("将从第二阶段开始继续训练...")
        
        # 保存推断的状态，以便下次加载
        try:
            with open('training_state.json', 'w') as f:
                json.dump(inferred_state, f)
            print("推断的训练状态已保存到training_state.json")
        except Exception as e:
            print(f"保存推断的训练状态失败: {e}，但训练将继续")
        
        return inferred_state
    
    # 如果没有找到任何状态信息，则从头开始
    print("未找到训练状态文件或模型权重，将从头开始训练")
    return {'epoch': 0, 'batch': 0, 'stage': 1}


# 重新定义主训练逻辑部分 - 使用分阶段训练策略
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
    
    # 分阶段训练策略，根据训练状态决定从哪个阶段开始
    if use_diff_attention:
        # 如果是第一阶段或者从头开始
        if training_state['stage'] == 1 and training_state['epoch'] < 3:
            print("\n===== 阶段1: 冻结Transformer层，只训练差分注意力和MLM头 =====")
            # 冻结所有Transformer层
            frozen_layers = []
            
            for layer in model.layers:
                if ('transformer' in layer.name.lower() or 'embed' in layer.name.lower()) and hasattr(layer, 'trainable'):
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
        # 如果不使用差分注意力，直接训练所有轮次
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