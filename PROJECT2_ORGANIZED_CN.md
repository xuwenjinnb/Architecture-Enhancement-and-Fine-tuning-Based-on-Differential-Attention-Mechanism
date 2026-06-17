# Project 2 整理文档（Guwen-UNILM-main）

更新时间：2026-04-02

## 1. 项目定位

- 项目目录：`C:\Users\Administrator\Desktop\PythonProject1\time2\Guwen-UNILM-main`
- 研究主题：基于 UNILM/预训练语言模型的古文-现代文翻译，包含差分注意力结构增强（Differential Attention）
- 论文文稿：`3.docx`
- 架构图素材：`2.svg`、`3.svg`、`photo.html`

## 2. 论文内容与代码映射

- 基线模型（UNILM + 预训练骨干）
  - 训练：`train.py`
  - 评估：`eval.py`
- 控制组（仅增加普通 Transformer 层，非差分）
  - 训练：`train_with_original_transformer.py`
  - 评估：`eval2.py`
- 差分注意力模型（DiffTransformerLayer）
  - 核心层实现：`diff_attention_tf.py`
  - 训练：`train_with_diff.py`、`train_guwenbert_diff.py`
  - 评估：`eval_diff.py`、`eval_guwenbert_diff.py`
- BLEU 计算
  - `multi-bleu.perl`
  - `calculate_bleu.py`（辅助脚本）

## 3. 关键目录与文件

- `config.py`：统一配置入口（数据路径、模型路径、训练超参数、翻译方向）
- `data/`：训练与测试数据
  - `data/hist/ancient-test-shige.txt`：1756 行
  - `data/hist/modern-test-shige.txt`：1756 行
  - `data/hist/ancient-train.txt`：30000 行
  - `data/hist/modern-train.txt`：30000 行
  - `data/hist/ancient-valid.txt`：2000 行
  - `data/hist/modern-valid.txt`：2000 行
- `pretrained_models/`：BERT / RoBERTa / GuwenBERT 预训练权重
- `baocun/`：主要模型权重
  - `best_model.weights*`（基础）
  - `best_model_diff.weights*`（差分）
  - `best_model_original_transformer.weights*`（控制组）
- `outputs/`：预测文本输出
- `training_plots/`：训练曲线与训练报告

## 4. 当前配置状态（重点）

`config.py` 当前核心参数：

- `MAX_LEN = 128`
- `batch_size = 6`
- `steps_per_epoch = 8000`
- `epochs = 20`
- `Ancient2Modern = False`（即默认方向是现代文 -> 古文）
- `use_guwenbert = False`
- `use_bert = True`

当前训练数据路径默认是：

- `ANCIENT_TRAIN_PATH = data/src.txt`
- `MODERN_TRAIN_PATH = data/tgt.txt`

说明：

- `data/hist/` 下有完整的 train/valid/test 对齐数据。
- 如需切换到 `data/hist/*-train.txt`，可在 `config.py` 中改回相应路径。

## 5. 训练与评估流程（可直接执行）

在项目根目录执行：

```powershell
cd C:\Users\Administrator\Desktop\PythonProject1\time2\Guwen-UNILM-main
```

基础基线：

```powershell
python train.py
python eval.py
```

控制组（仅加普通 Transformer 层）：

```powershell
python train_with_original_transformer.py
python eval2.py
```

差分注意力组：

```powershell
python train_with_diff.py
python eval_diff.py
```

GuwenBERT 差分分支：

```powershell
python train_guwenbert_diff.py
python eval_guwenbert_diff.py
```

## 6. 结果文件定位

- 翻译输出：`outputs/hist/` 或 `outputs/liter/` 下的 `predict*.txt`
- BLEU 输出：`*_bleu.txt`
- 训练状态：`training_state.json`、`length_training_state.json`
- 训练图：`training_loss.png`、`training_metrics_mode3.png`、`training_plots/*.png`

## 7. 已识别的注意事项

- 代码中虽然有 RoBERTa 路径变量（`ROBERTA_*`），但多个主脚本实际 `checkpoint_path` 仍走 `BERT_*` 或 `GUWEN_*` 分支，需要手动确认是否按预期使用 RoBERTa。
- `train_with_diff.py` 与 `train_with_original_transformer.py` 都实现了分阶段训练逻辑（前 3 轮冻结主干、后续解冻微调），与论文描述一致。
- BLEU 评估依赖 `perl` 执行 `multi-bleu.perl`，本机需要可用的 Perl 环境。

## 8. 推荐最小复现实验

1. 在 `config.py` 中确认翻译方向、骨干模型、训练数据路径。
2. 先跑控制组：`train_with_original_transformer.py` + `eval2.py`。
3. 再跑差分组：`train_with_diff.py` + `eval_diff.py`。
4. 对比两个 `*_bleu.txt` 结果与训练曲线。

