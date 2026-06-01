# SAM1 Mask Decoder Fine-Tuning 计划

## 1. 项目目标

- 验证 SAM1 是否能够通过少量监督适配隧道病害任务
- 建立 Fine-Tuned SAM1 Baseline
- 分析裂缝、渗水、剥落等病害的提升情况
- 为后续 Defect Embedding、Cross Attention、高低频模块等改进方法提供对照基线

---

## 2. 实验流程

原始 SAM1 Checkpoint

↓

加载 SAM1

↓

冻结 Image Encoder

↓

冻结 Prompt Encoder

↓

仅训练 Mask Decoder

↓

使用 Train Split 训练

↓

使用 Val Split 验证

↓

保存最佳 Checkpoint

↓

Val Split 评估

↓

与原始 SAM1 Val Baseline 对比

---

## 3. 新增目录结构

新增如下目录：

sam_defect/

└── fine_tuning/

    ├── models/
    │
    │   ├── sam1_decoder_ft.py
    │   └── __init__.py
    │
    ├── scripts/
    │
    │   ├── train_decoder.py
    │   ├── eval_decoder.py
    │
    ├── modules/
    │
    │   ├── losses.py
    │   ├── metrics.py
    │   ├── checkpoint.py
    │   └── visualization.py
    │
    └── __init__.py

---

## 4. 微调策略

训练配置：

Image Encoder → 冻结

Prompt Encoder → 冻结

Mask Decoder → 全量训练

训练开始时输出一次：

* 总参数量
* 可训练参数量
* 可训练参数占比

确认只有 Mask Decoder 被训练。

---

## 5. 数据集

使用已有划分：

- /data/splits/train：训练
- /data/splits/val：验证与当前阶段评估
- /data/splits/test：暂时不使用，最终统一测试时再使用

当前阶段只在 val 上评估 Fine-Tuned SAM1，不使用 test 调参或汇报阶段性结果。

---

## 6. Prompt 生成策略

Box Prompt 和 Point Prompt 均需要支持训练，并保持与原始 SAM1 Baseline 的 Prompt 生成逻辑一致。

### Box Prompt

根据 Ground Truth Mask 自动生成 Bounding Box。

每次训练样本包含：

- image
- instance_mask
- prompt
- target_mask

target_mask 为当前病害实例对应的二值 Mask。

要求：

* 找到所有前景像素
* 计算 xmin、ymin、xmax、ymax
* 加入轻微随机扰动
* 保证 Box 不超出图像边界

### Point Prompt

Point Prompt 作为与原始 SAM1 Baseline 对齐的补充训练方式。

要求：

* 根据 GT Mask 生成 Point Prompt
* 使用与原始 eval_sam1.py 相同的中心点生成逻辑
* 采用 Distance Transform 计算距离边界最远的前景点
* Point Label = 1
* 空 Mask 跳过


---

## 7. 损失函数设计

当前阶段按照单实例二值分割训练 SAM Decoder。

训练 Loss：

BCEWithLogitsLoss + DiceLoss

作用：

BCE：

* 像素级前景/背景监督

Dice：

* 缓解类别不平衡
* 提升细长裂缝分割效果

最终 Loss：

Loss = BCE + Dice

Dice Loss 实现在：

sam_defect/fine_tuning/modules/losses.py

注意：

当前阶段保持 SAM 原始 Promptable Segmentation 结构，不修改 Decoder 输出维度。所有病害统一视为前景（Defect），背景为 Background。训练完成后再按照病害类别分别统计评估指标。

---

## 8. 训练脚本

新增：

sam_defect/fine_tuning/scripts/train_decoder.py

支持参数：

* sam_checkpoint
* model_type
* train_dir
* val_dir
* output_dir
* prompt_type
* epochs
* batch_size
* learning_rate
* weight_decay
* num_workers
* device
* seed

推荐默认参数：

* model_type = vit_b
* epochs = 50
* batch_size = 1
* learning_rate = 1e-4
* weight_decay = 1e-4

---

## 9. Evaluation

新增独立评估脚本：

sam_defect/fine_tuning/scripts/eval_decoder.py

不修改原始 scripts/eval_sam1.py，避免影响已经完成的 SAM1 Baseline 评估流程。

eval_decoder.py 的评估逻辑必须与原始 SAM1 Baseline 完全一致，尤其要与 ~/tunnel_inspection/scripts/analyze_results.py 中的结果分析逻辑保持一致，保证 Fine-Tuned SAM1 与原始 SAM1 的结果可以直接对比。


eval_decoder.py 应尽可能复用 scripts/eval_sam1.py 中已有函数。

除加载 Fine-Tuned Decoder 外，不要重复实现评估逻辑。

1. 加载原始 SAM1
2. 加载 Fine-Tuned Decoder Checkpoint
3. 替换原始 Mask Decoder
4. 使用相同的 prompt 生成方式
5. 使用与原始 SAM1 Baseline 完全相同的 IoU、Dice、Precision、Recall 计算方式
6. 保持与 scripts/analyze_results.py 兼容的 results.csv、badcases.csv 字段格式
7. 输出 results.csv、badcases.csv 和可视化结果，字段命名与原始 SAM1 评估结果保持一致

当前阶段默认在 val split 上评估。

---

## 10. 需要完成的实验

当前阶段需要同时保留 Point Prompt 和 Box Prompt 两组 Fine-Tuned SAM1 实验，并与原始 SAM1 的 Point / Box Baseline 保持一致。

实验一：

SAM1 Decoder Fine-Tuning + Point Prompt

输出目录：

outputs/sam1_val_point_decoder_ft/

实验二：

SAM1 Decoder Fine-Tuning + Box Prompt

输出目录：

outputs/sam1_val_box_decoder_ft/

说明：

原始 SAM1 + Point Prompt 和 原始 SAM1 + Box Prompt 的 Baseline 结果已经完成，不需要在本计划中重复实现。

Fine-Tuned SAM1 的结果必须能够直接使用原始 scripts/analyze_results.py 进行分析和对比。

统计：

- IoU
- Dice
- Precision
- Recall

输出：

- 各病害类别统计结果
- Bad Cases
- 可视化结果

---

## 11. 开发要求

- 代码保持简洁、清晰、易维护
- 优先复用现有 SAM1 Baseline 代码
- 不要过度工程化
- 不要添加无意义的 print、测试代码或 demo 文件
- 仅实现当前实验所需功能
- 尽量减少对原始 SAM1 Baseline 的修改
- Codex 仅负责生成代码，不负责运行、调试和环境配置
