# -*- coding: utf-8 -*-
# 差分注意力模型评估脚本，用于评估train_with_diff.py训练的模型

import numpy as np
import os
import tensorflow as tf
import time
from bert4keras.models import build_transformer_model
from bert4keras.backend import keras, K
from bert4keras.tokenizers import Tokenizer, load_vocab
from bert4keras.snippets import AutoRegressiveDecoder
from config import ROBERTA_DICT_PATH, ROBERTA_CHECKPOINT_PATH, ROBERTA_CONFIG_PATH, BERT_CONFIG_PATH, \
    BERT_CHECKPOINT_PATH, BERT_DICT_PATH, BEST_MODEL_PATH, PREDICT_PATH, ANCIENT_TEST_PATH, \
    MODERN_TEST_PATH, GUWEN_DICT_PATH, GUWEN_CHECKPOINT_PATH, GUWEN_CONFIG_PATH, Ancient2Modern, \
    use_guwenbert, use_bert
import subprocess

# 导入差分注意力层
from diff_attention_tf import DiffTransformerLayer
from keras.models import Model
from keras.layers import Lambda, Dense

# 控制是否使用差分注意力机制的开关
use_diff_attention = True  # 设为True使用差分注意力模型，False使用普通模型

# 自定义偏置层，与训练脚本中保持一致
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

# 自动翻译类，与train_with_diff.py中的AutoTitle一致
class AutoTitle(AutoRegressiveDecoder):
    """seq2seq解码器
    """
    @AutoRegressiveDecoder.wraps(default_rtype='probas')
    def predict(self, inputs, output_ids, states):
        token_ids, segment_ids = inputs
        token_ids = np.concatenate([token_ids, output_ids], 1)
        segment_ids = np.concatenate([segment_ids, np.ones_like(output_ids)], 1)
        return self.model.predict([token_ids, segment_ids])[:, -1]

    def generate(self, text, topk=4, temperature=1.0):
        max_c_len = 512 - self.maxlen
        token_ids, segment_ids = self.tokenizer.encode(text, maxlen=max_c_len)
        output_ids = self.beam_search([token_ids, segment_ids], topk)
        return self.tokenizer.decode(output_ids)

# 构建模型函数
def build_model():
    """构建和加载模型，支持差分注意力"""
    print("开始构建和加载模型...")
    
    # bert配置
    config_path = GUWEN_CONFIG_PATH if use_guwenbert else BERT_CONFIG_PATH
    checkpoint_path = GUWEN_CHECKPOINT_PATH if use_guwenbert else BERT_CHECKPOINT_PATH
    dict_path = GUWEN_DICT_PATH if use_guwenbert else BERT_DICT_PATH
    
    # 根据是否使用差分注意力修改模型保存路径
    model_path = BEST_MODEL_PATH
    if use_diff_attention:
        if not model_path.endswith('_diff.weights'):
            model_path = model_path.replace('.weights', '_diff.weights')
    else:
        if model_path.endswith('_diff.weights'):
            model_path = model_path.replace('_diff.weights', '.weights')
    
    print(f"模型路径: {model_path}")
    
    # 加载词表
    token_dict, keep_tokens = load_vocab(
        dict_path=dict_path,
        simplified=True,
        startswith=['[PAD]', '[UNK]', '[CLS]', '[SEP]'],
    )
    tokenizer = Tokenizer(token_dict, do_lower_case=True)
    
    print(f"原始词表大小: {len(token_dict)}")
    print(f"精简词表大小: {len(keep_tokens)}")
    
    # 构建模型
    if use_diff_attention:
        print("使用差分注意力模型...")
        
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
        
        # 添加差分注意力层
        if attention_mask is not None:
            diff_output = DiffTransformerLayer(
                d_model=768,  # BERT的隐藏层大小
                num_heads=12,  # BERT的注意力头数
                lambda_init=0.3,  # 差分注意力的lambda初始值
                dropout_rate=0.1  # dropout率
            )(x=last_layer_output, mask=attention_mask, training=None)
        else:
            diff_output = DiffTransformerLayer(
                d_model=768,
                num_heads=12,
                lambda_init=0.3,
                dropout_rate=0.1
            )(x=last_layer_output, training=None)
        
        # 使用与原始结构一致的MLM头
        mlm_dense = keras.layers.Dense(
            units=768,
            activation=tf.keras.activations.gelu,
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            name='MLM-Dense'
        )(diff_output)
        
        # LayerNormalization
        mlm_norm = keras.layers.LayerNormalization(name='MLM-Norm')(mlm_dense)
        
        # 获取词嵌入矩阵
        token_embedding_layer = bert_model.model.get_layer('Embedding-Token')
        
        # 使用嵌入层的权重进行预测
        mlm_pred = keras.layers.Lambda(
            lambda x: K.dot(x, K.transpose(token_embedding_layer.embeddings)),
            name='MLM-Pred'
        )(mlm_norm)
        
        # 添加偏置项
        mlm_bias = BiasLayer(
            output_dim=len(keep_tokens),
            name='MLM-Bias'
        )(mlm_pred)
        
        # 添加激活函数
        mlm_activation = keras.layers.Activation('softmax', name='MLM-Activation')(mlm_bias)
        
        # 构建完整模型
        model = keras.models.Model(bert_model.model.inputs, mlm_activation)
    else:
        print("使用标准BERT模型...")
        model = build_transformer_model(
            config_path,
            checkpoint_path,
            application='unilm',
            keep_tokens=keep_tokens,
            with_mlm=True
        )
    
    # 加载训练好的模型权重
    print(f"加载模型权重: {model_path}")
    try:
        model.load_weights(model_path).expect_partial()
        print("模型权重加载成功!")
    except Exception as e:
        print(f"模型权重加载失败: {e}")
        raise
    
    # 创建AutoTitle实例并设置模型和tokenizer
    autotitle = AutoTitle(start_id=None, end_id=tokenizer._token_end_id, maxlen=64)
    autotitle.model = model
    autotitle.tokenizer = tokenizer
    
    # 测试模型
    test_text = '春天到了，百花盛开'
    print(f"\n测试翻译 - 输入: '{test_text}'")
    result = autotitle.generate(test_text)
    print(f"翻译结果: '{result}'")
    
    return autotitle, tokenizer

def execute(command):
    """执行系统命令"""
    print(f"执行命令: {command}")
    (status, output) = subprocess.getstatusoutput(command)
    print(f"状态码: {status}")
    print(f"输出: {output}")
    return output

def sep(text):
    """将文本按字符分隔"""
    s = text.strip('\n')
    l = []
    for c in s:
        l.append(c)
    new_str = ' '.join(l)
    return new_str

def predict(autotitle, tokenizer, batch_size=4):
    """批量预测并保存结果"""
    # 根据翻译方向设置源文件和参考文件
    if Ancient2Modern:
        source_path = ANCIENT_TEST_PATH
        reference_path = MODERN_TEST_PATH
        direction = 'a2m'
    else:
        source_path = MODERN_TEST_PATH
        reference_path = ANCIENT_TEST_PATH
        direction = 'm2a'
    
    # 设置模型类型标记
    if use_guwenbert:
        model_type = 'G'
    else:
        model_type = 'B' if use_bert else 'R'
    
    # 构建预测结果保存路径
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = f"{PREDICT_PATH}_{model_type}_{direction}_diff{use_diff_attention}_{timestamp}.txt"
    
    print(f"\n开始批量预测...")
    print(f"源文件: {source_path}")
    print(f"参考文件: {reference_path}")
    print(f"结果保存路径: {save_path}")
    
    # 打开文件
    with open(source_path, 'r', encoding='utf-8') as f_source, \
         open(reference_path, 'r', encoding='utf-8') as f_reference, \
         open(save_path, 'w', encoding='utf-8') as f_output:
        
        source_lines = f_source.readlines()
        reference_lines = f_reference.readlines()
        
        # 确保源文件和参考文件行数匹配
        if len(source_lines) != len(reference_lines):
            print(f"警告: 源文件({len(source_lines)}行)和参考文件({len(reference_lines)}行)行数不匹配!")
        
        total = len(source_lines)
        print(f"总计 {total} 条数据需要翻译")
        
        # 批量预测
        for i, source_line in enumerate(source_lines):
            source_text = source_line.strip('\n')
            reference_text = reference_lines[i].strip('\n') if i < len(reference_lines) else "参考文本不可用"
            
            # 生成翻译
            print(f"翻译进度: {i+1}/{total} ({(i+1)/total*100:.1f}%)")
            try:
                result = autotitle.generate(source_text, topk=4, temperature=0.7)
                # 保存分词后的结果
                f_output.write(sep(result) + '\n')
                
                # 显示结果
                if (i+1) % 10 == 0 or i < 5 or i >= total-5:
                    print('-' * 50)
                    print(f"源文本: {source_text}")
                    print(f"参考翻译: {reference_text}")
                    print(f"模型翻译: {result}")
                    print('-' * 50)
            except Exception as e:
                print(f"翻译失败: {e}")
                f_output.write("翻译失败\n")
    
    print(f"\n预测完成，结果已保存至: {save_path}")
    return save_path

def calculate_bleu(result_path):
    """计算BLEU分数"""
    print("\n开始计算BLEU分数...")
    
    # 确定参考文件路径
    if Ancient2Modern:
        reference_path = MODERN_TEST_PATH
    else:
        reference_path = ANCIENT_TEST_PATH
    
    # 构建BLEU评分命令
    bleu_command = f'perl multi-bleu.perl {reference_path} < {result_path}'
    print(f"评分命令: {bleu_command}")
    
    # 执行命令并获取结果
    bleu_output = execute(bleu_command)
    
    # 保存BLEU结果
    bleu_save_path = f"{result_path}_bleu.txt"
    with open(bleu_save_path, 'w', encoding='utf-8') as f:
        f.write(bleu_output)
    
    print(f"BLEU评分已保存至: {bleu_save_path}")
    return bleu_output

def main():
    """主函数"""
    print("=" * 50)
    print("差分注意力模型评估工具")
    print("=" * 50)
    
    # 构建模型
    autotitle, tokenizer = build_model()
    
    # 批量预测
    result_path = predict(autotitle, tokenizer)
    
    # 计算BLEU分数
    bleu_result = calculate_bleu(result_path)
    print(f"\nBLEU评分结果: {bleu_result}")
    
    # 交互模式
    print("\n是否进入交互模式? (y/n)")
    choice = input().strip().lower()
    if choice == 'y':
        print("\n进入交互模式，输入文本后按回车进行翻译，输入'quit'或'exit'退出")
        while True:
            print("\n请输入文本:")
            text = input().strip()
            if text.lower() in ['quit', 'exit', 'q']:
                break
            if not text:
                continue
            
            # 生成翻译
            try:
                result = autotitle.generate(text, topk=4, temperature=0.7)
                print(f"翻译结果: {result}")
            except Exception as e:
                print(f"翻译失败: {e}")
    
    print("\n评估完成!")

if __name__ == '__main__':
    main() 