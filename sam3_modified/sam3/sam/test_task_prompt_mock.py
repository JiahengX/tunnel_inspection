# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# Mock 测试：验证 TaskPromptProcessor 和 mask_decoder 集成

import torch
import sys
import os

# 添加父目录到路径，以便正确导入 sam3 模块
# sam3_modified/  -> 需要添加 tunnel_inspection/ 到 sys.path
tunnel_inspection_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, tunnel_inspection_path)

from sam3.sam.task_prompt_processor import TaskPromptProcessor
from sam3.sam.mask_decoder import MaskDecoder
from sam3.sam.transformer import TwoWayTransformer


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
    assert task_emb.shape == (batch_size, embed_dim), f"任务嵌入形状错误: {task_emb.shape}"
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


def test_mask_decoder_integration():
    """测试 mask_decoder 中 TaskPromptProcessor 集成"""
    print("=" * 50)
    print("测试 mask_decoder TaskPromptProcessor 集成")
    print("=" * 50)

    # 创建 transformer
    transformer = TwoWayTransformer(
        depth=2,
        embedding_dim=256,
        num_heads=8,
        mlp_dim=2048,
        activation=type(torch.nn.GELU()),
    )

    # 创建 mask_decoder
    decoder = MaskDecoder(
        transformer_dim=256,
        transformer=transformer,
        num_multimask_outputs=3,
        activation=type(torch.nn.GELU()),
        iou_head_depth=3,
        iou_head_hidden_dim=256,
    )

    # 启用任务提示
    decoder.enable_task_prompt(embed_dim=256)
    assert decoder.use_task_prompt == True
    assert decoder.task_prompt_processor is not None
    print("[PASS] TaskPromptProcessor 启用成功")

    # 测试输入
    batch_size = 2
    embed_dim = 256
    h, w = 16, 16

    image_embeddings = torch.randn(batch_size, embed_dim, h, w)
    image_pe = torch.randn(1, embed_dim, h, w)
    sparse_prompt_embeddings = torch.randn(batch_size, 2, embed_dim)
    dense_prompt_embeddings = torch.randn(batch_size, embed_dim, h, w)
    task_ids = torch.tensor([0, 1])  # Crack, Spalling

    # 前向传播
    with torch.no_grad():
        masks, iou_pred, sam_tokens, obj_scores = decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=True,
            repeat_image=True,
            high_res_features=None,
            task_ids=task_ids,
        )

    # 验证输出
    assert masks.shape[0] == batch_size, f"masks batch 大小错误: {masks.shape[0]}"
    assert iou_pred.shape[0] == batch_size, f"iou_pred batch 大小错误"
    print(f"[PASS] 输出 batch 大小正确: masks={masks.shape}, iou_pred={iou_pred.shape}")

    # 测试不使用 task_ids 的情况（应该正常工作）
    with torch.no_grad():
        masks_no_task, iou_pred_no_task, _, _ = decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=True,
            repeat_image=True,
            high_res_features=None,
            task_ids=None,
        )
    print("[PASS] task_ids=None 时正常工作")

    print("\n✅ mask_decoder 集成测试通过!\n")


def test_mask_decoder_enable_task_prompt():
    """测试 enable_task_prompt 方法"""
    print("=" * 50)
    print("测试 enable_task_prompt 方法")
    print("=" * 50)

    # 创建 transformer
    transformer = TwoWayTransformer(
        depth=2,
        embedding_dim=256,
        num_heads=8,
        mlp_dim=2048,
        activation=type(torch.nn.GELU()),
    )

    # 创建 mask_decoder
    decoder = MaskDecoder(
        transformer_dim=256,
        transformer=transformer,
        num_multimask_outputs=3,
    )

    # 默认状态
    assert decoder.use_task_prompt == False
    assert decoder.task_prompt_processor is None
    print("[PASS] 默认状态正确: use_task_prompt=False, task_prompt_processor=None")

    # 启用
    decoder.enable_task_prompt(embed_dim=256)
    assert decoder.use_task_prompt == True
    assert decoder.task_prompt_processor is not None
    print("[PASS] 启用后状态正确: use_task_prompt=True")

    # 测试不同 embed_dim
    decoder2 = MaskDecoder(
        transformer_dim=128,
        transformer=transformer,
        num_multimask_outputs=3,
    )
    decoder2.enable_task_prompt(embed_dim=128)
    assert decoder2.task_prompt_processor.embed_dim == 128
    print("[PASS] 不同 embed_dim 正确: 128")

    print("\n✅ enable_task_prompt 测试通过!\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("开始 Mock 测试")
    print("=" * 60 + "\n")

    try:
        test_task_prompt_processor()
        test_task_prompt_processor_vocab()
        test_mask_decoder_integration()
        test_mask_decoder_enable_task_prompt()

        print("=" * 60)
        print("🎉 所有测试通过!")
        print("=" * 60)
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)