import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, LambdaLR
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import math

from dataset import TranslationDataset, collate_fn, prepare_data
from model import Transformer, generate_square_subsequent_mask, create_padding_mask


def get_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps):
    """Warmup + Cosine Annealing学习率调度器"""
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Warmup阶段：线性增长
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine Annealing阶段：余弦衰减
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def train_epoch(model, dataloader, optimizer, criterion, device, src_pad_id, tgt_pad_id, scheduler=None, grad_clip=1.0):
    model.train()
    total_loss = 0

    for src, tgt in tqdm(dataloader, desc="训练"):
        src, tgt = src.to(device), tgt.to(device)

        # 准备decoder输入和目标（去掉最后一个token作为输入，去掉第一个token作为目标）
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]

        # 创建masks
        src_padding_mask = create_padding_mask(src, src_pad_id).to(device)
        tgt_padding_mask = create_padding_mask(tgt_input, tgt_pad_id).to(device)
        tgt_mask = generate_square_subsequent_mask(tgt_input.size(1), device)

        # 前向传播
        optimizer.zero_grad()
        output = model(src, tgt_input, tgt_mask=tgt_mask,
                      src_padding_mask=src_padding_mask,
                      tgt_padding_mask=tgt_padding_mask)

        # 计算损失（忽略padding）
        loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))

        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # 更新学习率（每个batch）
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device, src_pad_id, tgt_pad_id):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for src, tgt in tqdm(dataloader, desc="验证"):
            src, tgt = src.to(device), tgt.to(device)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            src_padding_mask = create_padding_mask(src, src_pad_id).to(device)
            tgt_padding_mask = create_padding_mask(tgt_input, tgt_pad_id).to(device)
            tgt_mask = generate_square_subsequent_mask(tgt_input.size(1), device)

            output = model(src, tgt_input, tgt_mask=tgt_mask,
                          src_padding_mask=src_padding_mask,
                          tgt_padding_mask=tgt_padding_mask)

            loss = criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
            total_loss += loss.item()

    return total_loss / len(dataloader)


def plot_curves(train_losses, val_losses, save_path='training_curves.png'):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False

    plt.figure(figsize=(12, 7))
    plt.plot(train_losses, label='训练损失 (Training Loss)', linewidth=2, marker='o', markersize=3)
    plt.plot(val_losses, label='验证损失 (Validation Loss)', linewidth=2, marker='s', markersize=3)
    plt.xlabel('训练轮次 (Epoch)', fontsize=12)
    plt.ylabel('损失值 (Loss)', fontsize=12)
    plt.title('Transformer翻译模型训练过程 - 损失曲线', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11, loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"训练曲线已保存到 {save_path}")


def main():
    # 超参数 - 精调优化配置
    BATCH_SIZE = 96               # 单GPU大batch size充分利用显存
    EPOCHS = 200                  # 增加训练轮次
    LEARNING_RATE = 0.00015       # 降低学习率，更稳定
    D_MODEL = 512                 # 保持模型维度
    NHEAD = 8
    NUM_LAYERS = 6                # 保持层数
    DIM_FEEDFORWARD = 2048        # 保持前馈网络维度
    DROPOUT = 0.2                 # 增加dropout防止过拟合
    LABEL_SMOOTHING = 0.1         # 保持标签平滑
    GRAD_CLIP = 0.5               # 更严格的梯度裁剪
    NUM_GPUS = 1                  # 暂时使用单GPU（DataParallel与mask不兼容）

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 检查GPU数量
    if torch.cuda.is_available():
        available_gpus = torch.cuda.device_count()
        print(f"检测到 {available_gpus} 张GPU")
        if available_gpus >= NUM_GPUS:
            print(f"将使用 {NUM_GPUS} 张GPU进行并行训练")
            gpu_ids = list(range(NUM_GPUS))
        else:
            print(f"可用GPU数量不足，将使用所有 {available_gpus} 张GPU")
            gpu_ids = list(range(available_gpus))
            NUM_GPUS = available_gpus
    else:
        print("未检测到GPU，使用CPU训练")
        NUM_GPUS = 0
        gpu_ids = []

    # 准备数据
    train_pairs, val_pairs, test_pairs, src_sp, tgt_sp = prepare_data()

    # 创建数据集
    train_dataset = TranslationDataset(
        [p[0] for p in train_pairs],
        [p[1] for p in train_pairs],
        src_sp, tgt_sp
    )
    val_dataset = TranslationDataset(
        [p[0] for p in val_pairs],
        [p[1] for p in val_pairs],
        src_sp, tgt_sp
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # 创建模型
    model = Transformer(
        src_vocab_size=src_sp.vocab_size(),
        tgt_vocab_size=tgt_sp.vocab_size(),
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_LAYERS,
        num_decoder_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT
    ).to(device)

    # 多GPU并行训练
    if NUM_GPUS > 1:
        print(f"使用DataParallel在GPU {gpu_ids}上并行训练")
        model = nn.DataParallel(model, device_ids=gpu_ids)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 优化器和损失函数
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)

    # 计算总训练步数
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = len(train_loader) * 10  # 前10个epoch进行warmup（更长的warmup）

    # 使用Warmup + Cosine Annealing调度器
    scheduler = get_warmup_cosine_scheduler(optimizer, warmup_steps, total_steps)

    criterion = nn.CrossEntropyLoss(ignore_index=tgt_sp.pad_id(), label_smoothing=LABEL_SMOOTHING)

    print(f"总训练步数: {total_steps}, Warmup步数: {warmup_steps}")

    # 训练循环
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device,
                                src_sp.pad_id(), tgt_sp.pad_id(), scheduler, GRAD_CLIP)
        val_loss = validate(model, val_loader, criterion, device,
                           src_sp.pad_id(), tgt_sp.pad_id())

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        print(f"训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}, 学习率: {current_lr:.6f}")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # 如果使用DataParallel，保存model.module.state_dict()
            model_state = model.module.state_dict() if NUM_GPUS > 1 else model.state_dict()
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_state,
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, 'best_model.pt')
            print(f"保存最佳模型 (验证损失: {val_loss:.4f})")

    # 绘制训练曲线
    plot_curves(train_losses, val_losses)

    print("\n训练完成！")
    print(f"最佳验证损失: {best_val_loss:.4f}")


if __name__ == '__main__':
    main()
