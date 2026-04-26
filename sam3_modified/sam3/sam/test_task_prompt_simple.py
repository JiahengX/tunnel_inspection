# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# 简化 Mock 测试：只测试 TaskPromptProcessor 基本功能

import torch
import sys
import os

# 直接读取并执行 task_prompt_processor.py 的代码，避免 import 问题
exec(open(os.path.join(os.path.dirname(__file__), "task_prompt_processor.py")).read())


def test_task_prompt_processor():
    """测试 TaskPromptProcessor 基本功能"""
    print("=" * 50)
    print("测试 TaskPromptProcessor 基本功能")
    print("=" * 50)

    # 创建处理器
    processor = TaskPromptProcessor(
        embed_dim=256,
        task_vocab_size=4,
        fusion_num_heads=8,
        dropout=0.1,
    )
    processor.eval()

    # 测试输入
    batch_size = 2
    seq_len = 64
    embed_dim = 256

    # 4D 输入 [B, C, H, W]
    image_features_4d = torch.randn(batch_size, embed_dim, 8, 8)
    task_ids = torch.tensor([0, 1])  # Crack, Spalling

    # 前向传播
    with torch.no_grad():
        enhanced = processor(image_features_4d, task_ids)

    # 验证输出形状
    assert enhanced.shape == image_features_4d.shape, f"形状不匹配: {enhanced.shape} vs {image_features_4d.shape}"
    print(f"[PASS] 输出形状正确: {enhanced.shape}")

    # 测试 3D 输入 [B, seq_len, C]
    image_features_3d = torch.randn(batch_size, seq_len, embed_dim)
    with torch.no_grad():
        enhanced_3d = processor(image_features_3d, task_ids)

    assert enhanced_3d.shape == image_features_3d.shape, f"3D 形状不匹配"
    print(f"[PASS] 3D 输入输出形状正确: {enhanced_3d.shape}")

    # 测试门控机制
    assert hasattr(processor, 'gate'), "缺少 gate 参数"
    print(f"[PASS] 门控参数存在: {processor.gate.shape}")

    # 测试任务嵌入
    task_emb = processor.get_task_embedding(task_ids)
    # 当 task_ids 是 1D [B] 时，返回 [B, 1, D]
    assert task_emb.shape == (batch_size, 1, embed_dim), f"任务嵌入形状错误: {task_emb.shape}"
    print(f"[PASS] 任务嵌入形状正确: {task_emb.shape}")

    print("\n✅ TaskPromptProcessor 所有测试通过!\n")


def test_task_prompt_processor_vocab():
    """测试任务词汇表"""
    print("=" * 50)
    print("测试任务词汇表")
    print("=" * 50)

    # 验证词汇表
    assert TaskPromptProcessor.TASK_VOCAB["Crack"] == 0
    assert TaskPromptProcessor.TASK_VOCAB["Spalling"] == 1
    assert TaskPromptProcessor.TASK_VOCAB["Water stain"] == 2
    assert TaskPromptProcessor.TASK_VOCAB["exposed rebar"] == 3
    print("[PASS] 词汇表正确: Crack=0, Spalling=1, Water stain=2, exposed rebar=3")

    # 测试标签编码
    labels = ["Crack", "Spalling", "Water stain", "exposed rebar"]
    encoded = TaskPromptProcessor.encode_text_labels(labels)
    assert encoded == [0, 1, 2, 3], f"编码错误: {encoded}"
    print(f"[PASS] 标签编码正确: {labels} -> {encoded}")

    print("\n✅ 词汇表测试通过!\n")


def test_task_prompt_processor_gate():
    """测试门控机制"""
    print("=" * 50)
    print("测试门控机制")
    print("=" * 50)

    processor = TaskPromptProcessor(embed_dim=256)
    processor.eval()

    # 验证门控初始值
    assert processor.gate.shape == torch.Size([1]), f"gate 形状错误: {processor.gate.shape}"
    print(f"[PASS] gate 初始形状: {processor.gate.shape}")
    print(f"[INFO] gate 初始值: {processor.gate.item():.4f}")

    # 测试门控效果
    batch_size = 2
    image_features = torch.randn(batch_size, 256, 8, 8)
    task_ids = torch.tensor([0, 1])

    with torch.no_grad():
        enhanced = processor(image_features, task_ids)

    # 验证增强后的特征与原始特征有差异
    diff = torch.abs(enhanced - image_features).mean().item()
    print(f"[PASS] 增强特征与原始特征差异: {diff:.6f}")
    assert diff > 0, "增强特征应该与原始特征不同"

    print("\n✅ 门控机制测试通过!\n")


def test_task_prompt_processor_config():
    """测试配置类"""
    print("=" * 50)
    print("测试 TaskPromptProcessorConfig")
    print("=" * 50)

    config = TaskPromptProcessorConfig.from_dict({})
    assert config["embed_dim"] == 256
    assert config["task_vocab_size"] == 4
    assert config["fusion_num_heads"] == 8
    print(f"[PASS] 默认配置正确: {config}")

    # 测试自定义配置
    custom_config = TaskPromptProcessorConfig.from_dict({
        "embed_dim": 128,
        "fusion_num_heads": 4,
    })
    assert custom_config["embed_dim"] == 128
    assert custom_config["fusion_num_heads"] == 4
    assert custom_config["task_vocab_size"] == 4  # 固定为4
    print(f"[PASS] 自定义配置正确: {custom_config}")

    print("\n✅ 配置类测试通过!\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("开始 Mock 测试 (仅 TaskPromptProcessor)")
    print("=" * 60 + "\n")

    try:
        test_task_prompt_processor()
        test_task_prompt_processor_vocab()
        test_task_prompt_processor_gate()
        test_task_prompt_processor_config()

        print("=" * 60)
        print("🎉 所有测试通过!")
        print("=" * 60)
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)