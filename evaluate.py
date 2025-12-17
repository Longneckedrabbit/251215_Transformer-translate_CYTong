import torch
import sentencepiece as spm
from tqdm import tqdm
import sacrebleu

from model import Transformer, beam_search
from dataset import load_data


def translate_sentence(model, sentence, src_sp, tgt_sp, device, beam_size=5):
    """翻译单个句子（使用Beam Search）"""
    model.eval()

    # 编码输入句子
    src_ids = [src_sp.bos_id()] + src_sp.encode(sentence, out_type=int) + [src_sp.eos_id()]
    src = torch.tensor([src_ids], device=device)

    # Beam Search解码
    tgt_ids = beam_search(model, src, src_sp, tgt_sp, beam_size=beam_size, device=device)

    # 解码为文本（去掉BOS和EOS）
    tgt_ids = [id for id in tgt_ids if id not in [tgt_sp.bos_id(), tgt_sp.eos_id(), tgt_sp.pad_id()]]
    translation = tgt_sp.decode(tgt_ids)

    return translation


def evaluate_on_test(model, test_pairs, src_sp, tgt_sp, device, beam_size=5, output_file='pred.txt'):
    """在测试集上评估并生成翻译（使用Beam Search）"""
    model.eval()

    predictions = []
    references = []

    print(f"正在生成翻译（Beam Size={beam_size}）...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for src_text, tgt_text in tqdm(test_pairs):
            translation = translate_sentence(model, src_text, src_sp, tgt_sp, device, beam_size=beam_size)
            predictions.append(translation)
            references.append(tgt_text)

            # 写入文件
            f.write(translation + '\n')

    print(f"翻译结果已保存到 {output_file}")

    # 计算BLEU分数
    bleu = sacrebleu.corpus_bleu(predictions, [references])

    return bleu, predictions, references


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载分词器
    print("加载分词器...")
    src_sp = spm.SentencePieceProcessor()
    src_sp.load('src_sp.model')
    tgt_sp = spm.SentencePieceProcessor()
    tgt_sp.load('tgt_sp.model')

    # 加载测试数据
    print("加载测试数据...")
    _, _, test_pairs = load_data('train.txt', 'test.txt')
    print(f"测试集大小: {len(test_pairs)}")

    # 创建模型（使用与训练时相同的配置）
    print("创建模型...")
    model = Transformer(
        src_vocab_size=src_sp.vocab_size(),
        tgt_vocab_size=tgt_sp.vocab_size(),
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=0.1
    ).to(device)

    # 加载最佳模型
    print("加载最佳模型...")
    checkpoint = torch.load('best_model.pt', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"已加载模型 (Epoch {checkpoint['epoch']}, 验证损失: {checkpoint['val_loss']:.4f})")

    # 评估（使用Beam Search，beam_size=5）
    BEAM_SIZE = 5
    bleu, predictions, references = evaluate_on_test(model, test_pairs, src_sp, tgt_sp, device, beam_size=BEAM_SIZE)

    # 输出结果
    print("\n" + "="*60)
    print("评估结果")
    print("="*60)
    print(f"BLEU分数: {bleu.score:.2f}")
    print(f"BLEU详细: {bleu}")
    print("="*60)

    # 保存BLEU日志
    with open('bleu_log.txt', 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("Transformer英中翻译 - 评估结果\n")
        f.write("="*60 + "\n\n")
        f.write(f"测试集大小: {len(test_pairs)}\n")
        f.write(f"BLEU分数: {bleu.score:.2f}\n")
        f.write(f"BLEU详细信息:\n{bleu}\n\n")
        f.write("="*60 + "\n")
        f.write("示例翻译 (前10条):\n")
        f.write("="*60 + "\n\n")

        for i in range(min(10, len(test_pairs))):
            f.write(f"[{i+1}]\n")
            f.write(f"源文本: {test_pairs[i][0]}\n")
            f.write(f"参考译文: {references[i]}\n")
            f.write(f"模型译文: {predictions[i]}\n")
            f.write("\n")

    print("\nBLEU日志已保存到 bleu_log.txt")

    # 显示一些示例
    print("\n示例翻译:")
    print("-"*60)
    for i in range(min(5, len(test_pairs))):
        print(f"\n源文本: {test_pairs[i][0]}")
        print(f"参考译文: {references[i]}")
        print(f"模型译文: {predictions[i]}")


if __name__ == '__main__':
    main()
