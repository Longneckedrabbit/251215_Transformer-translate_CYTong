import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, nhead=8,
                 num_encoder_layers=4, num_decoder_layers=4, dim_feedforward=1024,
                 dropout=0.1, max_len=128):
        super().__init__()

        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None,
                src_padding_mask=None, tgt_padding_mask=None):
        # Embedding + Positional Encoding
        src_emb = self.dropout(self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model)))
        tgt_emb = self.dropout(self.pos_encoder(self.tgt_embedding(tgt) * math.sqrt(self.d_model)))

        # Transformer
        output = self.transformer(
            src_emb, tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            memory_mask=None,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask
        )

        return self.fc_out(output)

    def encode(self, src, src_mask=None, src_padding_mask=None):
        src_emb = self.pos_encoder(self.src_embedding(src) * math.sqrt(self.d_model))
        return self.transformer.encoder(src_emb, mask=src_mask, src_key_padding_mask=src_padding_mask)

    def decode(self, tgt, memory, tgt_mask=None, tgt_padding_mask=None, memory_padding_mask=None):
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        return self.transformer.decoder(
            tgt_emb, memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_padding_mask
        )


def generate_square_subsequent_mask(sz, device):
    """生成decoder的causal mask"""
    mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask


def create_padding_mask(seq, pad_id=0):
    """生成padding mask"""
    return (seq == pad_id)


def greedy_decode(model, src, src_sp, tgt_sp, max_len=128, device='cuda'):
    """贪婪解码生成翻译"""
    model.eval()
    src = src.to(device)

    # 编码源序列
    src_padding_mask = create_padding_mask(src, pad_id=src_sp.pad_id()).to(device)
    memory = model.encode(src, src_padding_mask=src_padding_mask)

    # 初始化目标序列（只有BOS token）
    tgt = torch.tensor([[tgt_sp.bos_id()]], device=device)

    for _ in range(max_len - 1):
        tgt_mask = generate_square_subsequent_mask(tgt.size(1), device)
        output = model.decode(tgt, memory, tgt_mask=tgt_mask, memory_padding_mask=src_padding_mask)
        logits = model.fc_out(output[:, -1])
        next_token = logits.argmax(dim=-1, keepdim=True)

        tgt = torch.cat([tgt, next_token], dim=1)

        if next_token.item() == tgt_sp.eos_id():
            break

    return tgt.squeeze(0).cpu().tolist()


def beam_search(model, src, src_sp, tgt_sp, beam_size=5, max_len=128, device='cuda'):
    """Beam Search解码生成翻译"""
    model.eval()
    src = src.to(device)

    # 编码源序列
    src_padding_mask = create_padding_mask(src, pad_id=src_sp.pad_id()).to(device)
    memory = model.encode(src, src_padding_mask=src_padding_mask)

    # 扩展memory以匹配beam_size
    memory = memory.repeat(beam_size, 1, 1)
    src_padding_mask = src_padding_mask.repeat(beam_size, 1)

    # 初始化beam: [(序列, 累积log概率)]
    beams = [(torch.tensor([[tgt_sp.bos_id()]], device=device), 0.0)]
    completed = []

    for _ in range(max_len - 1):
        candidates = []

        for seq, score in beams:
            # 如果已经生成EOS，直接加入completed
            if seq[0, -1].item() == tgt_sp.eos_id():
                completed.append((seq, score))
                continue

            # 解码当前序列
            tgt_mask = generate_square_subsequent_mask(seq.size(1), device)
            seq_expanded = seq.repeat(beam_size, 1)
            output = model.decode(seq_expanded[:1], memory[:1], tgt_mask=tgt_mask,
                                memory_padding_mask=src_padding_mask[:1])
            logits = model.fc_out(output[:, -1])
            log_probs = torch.log_softmax(logits, dim=-1)

            # 获取top-k个token
            topk_probs, topk_ids = torch.topk(log_probs[0], beam_size)

            for prob, token_id in zip(topk_probs, topk_ids):
                new_seq = torch.cat([seq, token_id.unsqueeze(0).unsqueeze(0)], dim=1)
                new_score = score + prob.item()
                candidates.append((new_seq, new_score))

        # 如果没有候选了，退出
        if not candidates:
            break

        # 选择top beam_size个候选
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_size]

        # 如果所有beam都完成了，退出
        if all(seq[0, -1].item() == tgt_sp.eos_id() for seq, _ in beams):
            completed.extend(beams)
            break

    # 合并completed和未完成的beams
    all_beams = completed + beams
    if not all_beams:
        return [tgt_sp.bos_id(), tgt_sp.eos_id()]

    # 选择得分最高的序列（归一化by长度）
    best_seq = max(all_beams, key=lambda x: x[1] / len(x[0][0]))
    return best_seq[0].squeeze(0).cpu().tolist()
