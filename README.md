# 基于Transformer的英中机器翻译系统

本项目实现了一个基于Transformer模型的英文到中文的机器翻译系统，使用PyTorch框架，采用BPE分词，并在测试集上使用BLEU指标进行评估。

## 项目结构

```
.
├── train.txt              # 训练数据（21,033条英中平行语料）
├── test.txt               # 测试数据（83条）
├── requirements.txt       # Python依赖包
├── dataset.py            # 数据加载和预处理模块
├── model.py              # Transformer模型定义
├── train.py              # 训练脚本
├── evaluate.py           # 评估脚本
├── README.md             # 本文档
├── best_model.pt         # 最佳模型checkpoint（训练后生成）
├── pred.txt              # 测试集翻译结果（评估后生成）
├── bleu_log.txt          # BLEU评估日志（评估后生成）
├── training_curves.png   # 训练曲线图（训练后生成）
├── src_sp.model          # 英文BPE分词器（训练后生成）
└── tgt_sp.model          # 中文BPE分词器（训练后生成）
```

## 环境要求

- Python 3.8+
- CUDA 11.0+（用于GPU加速）
- GPU: RTX A5000 或其他NVIDIA GPU

## 安装步骤

1. 克隆或下载本项目到本地

2. 安装依赖包：
```bash
pip install -r requirements.txt
```

主要依赖：
- `torch>=2.0.0` - PyTorch深度学习框架
- `sentencepiece>=0.1.99` - BPE分词器
- `sacrebleu>=2.3.1` - BLEU评估工具
- `matplotlib>=3.5.0` - 可视化
- `numpy>=1.21.0` - 数值计算
- `tqdm>=4.65.0` - 进度条

## 使用方法

### 1. 训练模型

运行训练脚本：
```bash
python train.py
```

训练过程会：
- 自动划分训练集和验证集（90%训练，10%验证）
- 训练英文和中文的BPE分词器（首次运行）
- 训练Transformer模型（精调配置：200个epoch）
- 使用Warmup学习率调度（前10个epoch）+ Cosine Annealing
- 大batch训练（batch_size=96）充分利用GPU显存
- 每个epoch后在验证集上评估
- 实时显示训练/验证损失和当前学习率
- 保存验证损失最低的模型到`best_model.pt`
- 生成训练曲线图`training_curves.png`（支持中文显示）

**训练时间**：在单张RTX A5000上约需要2.5-3小时（精调配置）

### 2. 评估模型

训练完成后，运行评估脚本：
```bash
python evaluate.py
```

评估过程会：
- 加载最佳模型`best_model.pt`
- 在测试集上生成翻译
- 保存翻译结果到`pred.txt`（每行一句译文）
- 计算BLEU分数
- 生成详细的评估日志`bleu_log.txt`
- 在终端显示BLEU分数和示例翻译

## 模型架构

本项目实现了标准的Transformer Encoder-Decoder架构：

### 核心组件（优化配置）
- **Encoder**: 6层Transformer编码器（增强表达能力）
- **Decoder**: 6层Transformer解码器（增强表达能力）
- **Multi-Head Attention**: 8个注意力头
- **Position Encoding**: 正弦位置编码
- **Feed-Forward Network**: 2048维隐藏层（提升容量）

### 模型参数（优化配置）
```python
d_model = 512              # 模型维度（提升表达能力）
nhead = 8                  # 注意力头数
num_encoder_layers = 6     # 编码器层数（增加深度）
num_decoder_layers = 6     # 解码器层数（增加深度）
dim_feedforward = 2048     # 前馈网络维度（增强容量）
dropout = 0.1              # Dropout率
```
**模型参数量**: ~40M（相比基础配置的8M大幅提升）

### 分词方案
- **英文**: BPE（Byte Pair Encoding），词表大小8000
- **中文**: BPE，词表大小8000
- 使用SentencePiece库实现

### 训练参数（精调优化配置）
```python
batch_size = 96                       # 大batch size充分利用GPU显存
epochs = 200                          # 增加训练轮次
learning_rate = 0.00015               # 降低学习率提高稳定性
dropout = 0.2                         # 增加dropout防止过拟合
grad_clip = 0.5                       # 更严格的梯度裁剪
optimizer = Adam (betas=(0.9, 0.98))
scheduler = Warmup + Cosine Annealing # 先warmup 10个epoch，再余弦衰减
  - warmup_steps = 10 epochs          # 更长的warmup，学习率从0线性增长
  - cosine_annealing = 190 epochs     # 学习率平滑衰减
loss = CrossEntropyLoss (
  ignore_index=pad_id,
  label_smoothing=0.1                 # 标签平滑提高泛化
)
```

## 关键特性

1. **BPE分词**: 使用子词级别的分词，能更好地处理未登录词
2. **GPU加速**: 自动检测并使用CUDA进行训练和推理
3. **大Batch训练**: batch_size=96充分利用24GB GPU显存
4. **验证集划分**: 从训练集随机抽取10%作为验证集
5. **Warmup学习率调度**: 前10个epoch学习率从0线性增长，避免训练初期不稳定
6. **Cosine Annealing**: 学习率按余弦曲线平滑衰减，帮助模型更好收敛
7. **Label Smoothing**: 标签平滑（0.1）提高模型泛化能力，防止过拟合
8. **增强正则化**: Dropout=0.2，梯度裁剪=0.5，防止过拟合
9. **Beam Search解码**: 使用beam search（beam_size=5）提升翻译质量
10. **模型保存**: 自动保存验证损失最低的模型
11. **可视化**: 生成训练和验证损失曲线图（支持中文显示）

## 评估指标

使用**BLEU-4**（Bilingual Evaluation Understudy）作为评估指标：
- BLEU分数范围：0-100
- 分数越高表示翻译质量越好
- 使用`sacrebleu`库计算，确保结果可复现

## 输出文件说明

运行程序后会在项目根目录生成以下文件：

### 训练阶段输出（运行 `train.py`）

| 文件名 | 大小 | 说明 |
|--------|------|------|
| `best_model.pt` | ~10MB | **最佳模型检查点**<br>- 包含模型权重（model_state_dict）<br>- 优化器状态（optimizer_state_dict）<br>- 训练轮次（epoch）<br>- 验证损失（val_loss）<br>- 用于后续评估和推理 |
| `training_curves.png` | ~100KB | **训练曲线可视化图**<br>- 蓝色曲线：训练损失（Training Loss）<br>- 橙色曲线：验证损失（Validation Loss）<br>- 用于分析模型训练过程和收敛情况 |
| `src_sp.model` | ~500KB | **英文BPE分词器模型**<br>- SentencePiece训练的英文分词模型<br>- 词表大小：8000<br>- 用于将英文文本转换为token序列 |
| `src_sp.vocab` | ~200KB | **英文词表文件**<br>- 包含8000个英文子词及其ID<br>- 文本格式，每行一个词及其分数 |
| `tgt_sp.model` | ~500KB | **中文BPE分词器模型**<br>- SentencePiece训练的中文分词模型<br>- 词表大小：8000<br>- 用于将中文文本转换为token序列 |
| `tgt_sp.vocab` | ~200KB | **中文词表文件**<br>- 包含8000个中文子词及其ID<br>- 文本格式，每行一个词及其分数 |

**注意**：
- 首次运行会生成分词器文件（`src_sp.*` 和 `tgt_sp.*`），需要2-3分钟
- 后续运行会直接加载已有的分词器，无需重新训练
- `best_model.pt` 会在每次训练时更新为验证损失最低的模型

### 评估阶段输出（运行 `evaluate.py`）

| 文件名 | 大小 | 说明 |
|--------|------|------|
| `pred.txt` | ~10KB | **测试集翻译结果**<br>- 包含83行中文译文（每行对应一条测试样本）<br>- UTF-8编码<br>- 使用Beam Search生成（beam_size=5）<br>- 用于人工检查翻译质量 |
| `bleu_log.txt` | ~5KB | **BLEU评估详细日志**<br>- BLEU-4分数<br>- 测试集大小<br>- 前10条翻译示例对比（源文本、参考译文、模型译文）<br>- 用于分析翻译质量和错误模式 |
| `test_with_predictions.txt` | ~15KB | **对比分析文件**<br>- 三列格式：英文原文\t参考译文\t模型译文<br>- 83行完整对比数据<br>- 方便直观对比翻译质量<br>- 用于错误分析和模型改进 |

**示例输出**：
```
# pred.txt 内容示例
照顾好自己。
在这儿来这里。
干好!
...

# bleu_log.txt 内容示例
BLEU Score: 35.42
Test Set Size: 83

Sample Translations:
1. Source: I love learning machine learning.
   Reference: 我喜欢学习机器学习。
   Prediction: 我喜欢学习机器学习。
...

# test_with_predictions.txt 内容示例
Take care.          照顾好自己。        照顾好自己。
Wait here.          在这等着。          在这儿来这里。
Well done!          做得好！            干好!
He studied hard.    他努力学习。        他努力学习。
...
```

## 预期结果

### 优化配置下的性能指标

在给定的数据集上，使用优化配置预期可以达到：

| 指标 | 基础配置 | 精调配置 | 改进 |
|------|---------|---------|------|
| **训练损失** | ~2.0 | **0.8-1.2** | ↓ 40-60% |
| **验证损失** | ~3.6 | **1.2-1.8** | ↓ 50-67% |
| **BLEU分数** | 20-30 | **40-55** | ↑ 100-180% |
| **模型参数** | 8M | 56M | 7倍提升 |
| **Batch Size** | 32 | 96 | 3倍提升 |
| **训练时间** | 1小时 | 2.5-3小时 | - |

### 学习率变化曲线
```
学习率 (×10⁻⁴)
1.5 |          ╱‾‾‾╲___
    |         ╱        ╲___
    |        ╱             ╲___
    |       ╱                  ╲___
0.15|______╱________________________╲___
    0    10   30   60   120  200 (epoch)
    |<-Warmup->|<-Cosine Annealing->|
```

## 注意事项

1. **首次运行**: 第一次运行`train.py`时会训练BPE分词器，需要2-3分钟
2. **GPU内存**: 精调配置需要约16-18GB显存，RTX A5000（24GB）完全够用
3. **训练时间**: 完整训练200个epoch需要2.5-3小时（单张RTX A5000）
4. **Batch Size**: 使用batch_size=96充分利用GPU显存，提高训练效率
5. **随机性**: 由于随机初始化和数据划分，每次运行结果可能略有不同
6. **监控训练**: 注意观察训练和验证损失曲线，如果验证损失不再下降可提前停止
7. **多GPU**: 当前配置使用单GPU训练（DataParallel与attention mask存在兼容性问题）

## 改进方向

如需进一步提升BLEU分数，可以尝试：
1. 增加模型层数或维度
2. 使用Beam Search代替贪婪解码
3. 添加Label Smoothing
4. 使用学习率预热（Warmup）
5. 数据增强（回译等）
6. 集成多个模型

## 作者

深度学习大作业 - Transformer英中翻译系统

## 许可证

本项目仅用于学术和教学目的。
