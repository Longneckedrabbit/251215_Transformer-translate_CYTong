import torch
from torch.utils.data import Dataset
import sentencepiece as spm
import random
from pathlib import Path


class TranslationDataset(Dataset):
    def __init__(self, src_texts, tgt_texts, src_sp, tgt_sp, max_len=128):
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_sp = src_sp
        self.tgt_sp = tgt_sp
        self.max_len = max_len

    def __len__(self):
        return len(self.src_texts)

    def __getitem__(self, idx):
        src = self.src_texts[idx]
        tgt = self.tgt_texts[idx]

        # 编码为token ids
        src_ids = [self.src_sp.bos_id()] + self.src_sp.encode(src, out_type=int) + [self.src_sp.eos_id()]
        tgt_ids = [self.tgt_sp.bos_id()] + self.tgt_sp.encode(tgt, out_type=int) + [self.tgt_sp.eos_id()]

        # 截断
        src_ids = src_ids[:self.max_len]
        tgt_ids = tgt_ids[:self.max_len]

        return torch.tensor(src_ids), torch.tensor(tgt_ids)


def collate_fn(batch):
    """批处理函数，进行padding"""
    src_batch, tgt_batch = zip(*batch)

    # 获取最大长度
    src_max_len = max(len(s) for s in src_batch)
    tgt_max_len = max(len(t) for t in tgt_batch)

    # Padding
    src_padded = torch.zeros(len(src_batch), src_max_len, dtype=torch.long)
    tgt_padded = torch.zeros(len(tgt_batch), tgt_max_len, dtype=torch.long)

    for i, (src, tgt) in enumerate(zip(src_batch, tgt_batch)):
        src_padded[i, :len(src)] = src
        tgt_padded[i, :len(tgt)] = tgt

    return src_padded, tgt_padded


def load_data(train_file, test_file, val_ratio=0.1, seed=42):
    """加载并划分数据"""
    # 读取训练数据
    with open(train_file, 'r', encoding='utf-8') as f:
        train_lines = [line.strip() for line in f if line.strip()]

    # 解析英中对
    train_pairs = []
    for line in train_lines:
        parts = line.split('\t')
        if len(parts) == 2:
            train_pairs.append((parts[0].strip(), parts[1].strip()))

    # 随机划分训练集和验证集
    random.seed(seed)
    random.shuffle(train_pairs)

    val_size = int(len(train_pairs) * val_ratio)
    val_pairs = train_pairs[:val_size]
    train_pairs = train_pairs[val_size:]

    # 读取测试数据
    with open(test_file, 'r', encoding='utf-8') as f:
        test_lines = [line.strip() for line in f if line.strip()]

    test_pairs = []
    for line in test_lines:
        parts = line.split('\t')
        if len(parts) == 2:
            test_pairs.append((parts[0].strip(), parts[1].strip()))

    return train_pairs, val_pairs, test_pairs


def train_sentencepiece(pairs, model_prefix, vocab_size=8000):
    """训练SentencePiece分词器"""
    # 将文本写入临时文件
    temp_file = f"{model_prefix}_temp.txt"
    with open(temp_file, 'w', encoding='utf-8') as f:
        for src, tgt in pairs:
            f.write(src + '\n')

    # 训练SentencePiece
    spm.SentencePieceTrainer.train(
        input=temp_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type='bpe',
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3
    )

    # 删除临时文件
    Path(temp_file).unlink()

    # 加载模型
    sp = spm.SentencePieceProcessor()
    sp.load(f"{model_prefix}.model")
    return sp


def prepare_data(train_file='train.txt', test_file='test.txt',
                 src_vocab_size=8000, tgt_vocab_size=8000):
    """准备所有数据和分词器"""
    print("加载数据...")
    train_pairs, val_pairs, test_pairs = load_data(train_file, test_file)
    print(f"训练集: {len(train_pairs)}, 验证集: {len(val_pairs)}, 测试集: {len(test_pairs)}")

    # 训练英文分词器
    print("训练英文分词器...")
    src_sp = train_sentencepiece(train_pairs, 'src_sp', src_vocab_size)

    # 训练中文分词器
    print("训练中文分词器...")
    tgt_pairs = [(tgt, src) for src, tgt in train_pairs]  # 交换顺序
    tgt_sp = train_sentencepiece(tgt_pairs, 'tgt_sp', tgt_vocab_size)

    print(f"英文词表大小: {src_sp.vocab_size()}, 中文词表大小: {tgt_sp.vocab_size()}")

    return train_pairs, val_pairs, test_pairs, src_sp, tgt_sp
