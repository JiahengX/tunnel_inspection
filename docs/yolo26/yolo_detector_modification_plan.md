# YOLO26 Baseline 与 P2 检测头实验

## 1. 模型结构与目标

E0 Baseline 使用原始 YOLO26n 的 P3/P4/P5 三尺度检测，作为 P2 实验的对照。

E2 在 YOLO26n 的 P3/P4/P5 检测基础上增加 P2 高分辨率分支，以改善小 Crack 和小面积 Spalling 的检测。模型使用标准 Ultralytics 层，Detect 接收 P2/P3/P4/P5 四个尺度的特征。训练和评估类别为 Crack、Spalling、Water stain。

在输入为 `960 × 960` 时，四个 Detect 输入的形状分别为 `[B,32,240,240]`、`[B,64,120,120]`、`[B,128,60,60]` 和 `[B,256,30,30]`。

## 2. 训练配置

E0 Baseline 使用 `yolo_detector/configs/experiments/baseline.yaml`，默认输入尺寸为 960，运行目录为 `outputs/yolo/runs/baseline`。

E2 P2 的配置如下。

- 实验配置为 `yolo_detector/configs/experiments/p2.yaml`。
- 模型结构为 `yolo_detector/configs/models/yolo26_p2.yaml`。
- 训练使用 `data/derived/yolo/augmented/data.yaml` 和预训练权重 `checkpoints/weights/yolo26n.pt`。
- 默认训练 100 轮，batch size 为 16，输入尺寸为 960，运行目录为 `outputs/yolo/runs/p2`。

`p2_mapped.yaml` 复用相同模型、数据和训练设置，通过 `weight_mapping.layers` 指定主干和颈部层的映射，通过 `weight_mapping.detect` 按步幅指定 Detect 分支的映射。迁移在训练模型构建时完成，新层与不兼容张量保留初始化值。运行报告为 `outputs/yolo/runs/p2_mapped/weight_mapping.json`。

两个实验共用三分类增强数据。生成流程从 `data/current/data` 读取原始标注，按 `data/current/splits` 中的固定划分转换，再仅对训练集增强。生成命令见 [YOLO Detector](../../yolo_detector/README.md#prepare-the-dataset)。

从仓库根目录启动训练：

```bash
python yolo_detector/scripts/train.py
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped.yaml
```

## 3. 评估

记录 mAP50、mAP50-95、Precision、Recall 和各类别指标，重点检查小目标 AP/Recall、背景误检、显存和推理时延。比较已有模型结果时，使用相同的数据划分、输入尺寸和评估参数。

```bash
python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_mapped/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml
```

## 4. 实验元数据与可复现性

后续每个 run 都应保存一份**运行时解析后的实验快照**，至少包含：

- experiment config；
- model YAML；
- dataset YAML；
- dataset split 名称或版本，必要时附 split 文件校验值；
- git commit；
- Ultralytics、PyTorch、CUDA 及 Python 版本；
- pretrained weights 的路径、文件名，建议附校验值；
- seed；
- imgsz；
- batch size；
- epochs、optimizer、学习率及主要增强参数；
- 评估使用的 conf、NMS IoU、matching IoU 和后处理配置；
- 原生评估指标、Pipeline 后处理评估指标及各类别指标；
- 最佳 checkpoint 对应 epoch 和模型文件路径。

推荐每个 run 的产物结构如下。它是**运行时产物约定**，不是要求现在创建空目录：

```text
<run_dir>/
├── experiment.resolved.yaml  # 合并默认值和命令行覆盖后的完整配置
├── model.yaml                # 本次实际使用的模型结构快照
├── dataset.yaml              # 本次实际使用的数据配置快照
├── metadata.json             # git、依赖、CUDA、权重、seed 等环境元数据
├── weight_mapping.json       # 启用显式映射时记录迁移张量及跳过原因
├── metrics.json              # 机器可读指标
├── results.csv               # 逐 epoch 训练/验证结果（如训练框架生成）
├── weights/
└── badcases/                 # 仅在启用 bad-case 导出时生成
```

实验名称只用于阅读，不能代替上述元数据。恢复实验时不应依赖“记得当时用了什么参数”。
