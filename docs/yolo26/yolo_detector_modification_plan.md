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

## 5. P2 + LFP

LFP 对每条侧向特征做单层 Haar 分解，用 LL 的通道均值和最大值生成空间注意力，对 LH、HL、HH 加权，再对幅值低于 0.5 的加权系数选用高斯滤波结果。空间注意力使用无偏置的 7×7 卷积。高斯核为 3×3，初始 sigma 为 1.0，边缘采用官方实现的复制填充。Haar 边界采用零填充。[论文 §3.1](https://arxiv.org/html/2508.06878#S3.SS1) · [官方源码](https://github.com/mengduann/NS-FPN/blob/main/model/NS_FPN.py)

论文的 NS-FPN 先用 1×1 卷积将侧向特征统一为 64 通道，再结合 SFS 做自顶向下融合。本实验直接对 YOLO26n 的四条原通道侧向特征做净化，保留现有 FPN/PAN 的上采样、拼接、C3k2 和 Detect。L14 的输出同时进入 L15 与 L31，Detect 的分类隐藏宽度保持 32 通道。[论文 §3](https://arxiv.org/html/2508.06878#S3) · [官方 `NS_FPN.forward`](https://github.com/mengduann/NS-FPN/blob/main/model/NS_FPN.py#L228-L262)

官方 `ConvDWT` 把高频按子带优先展开，`ConvIDWT` 直接以通道优先 reshape，多通道时两步的布局不同。项目实现保留 `B×C×3×H′×W′`，只在逐通道 Gaussian 卷积时临时展开，并用原布局恢复。奇数边在右侧和底部各补至偶数，IDWT 后裁回原尺寸，避免参考实现的插值改变小波系数。[官方 DWT 与 IDWT 源码](https://github.com/mengduann/NS-FPN/blob/main/model/NS_FPN.py#L24-L63)

### 完整层索引

下表使用 960×960 输入，形状省略 batch 维。

| 层 | 模块 | 输入 | 输出 C×H×W |
|---:|---|---|---|
| L0 | Conv | 图像 | 16×480×480 |
| L1 | Conv | L0 | 32×240×240 |
| L2 | C3k2 | L1 | 64×240×240 |
| L3 | Conv | L2 | 64×120×120 |
| L4 | C3k2 | L3 | 128×120×120 |
| L5 | Conv | L4 | 128×60×60 |
| L6 | C3k2 | L5 | 128×60×60 |
| L7 | Conv | L6 | 256×30×30 |
| L8 | C3k2 | L7 | 256×30×30 |
| L9 | SPPF | L8 | 256×30×30 |
| L10 | C2PSA | L9 | 256×30×30 |
| L11 | LFP | L2 | 64×240×240 |
| L12 | LFP | L4 | 128×120×120 |
| L13 | LFP | L6 | 128×60×60 |
| L14 | LFP | L10 | 256×30×30 |
| L15 | Upsample ×2 | L14 | 256×60×60 |
| L16 | Concat | L15、L13 | 384×60×60 |
| L17 | C3k2 | L16 | 128×60×60 |
| L18 | Upsample ×2 | L17 | 128×120×120 |
| L19 | Concat | L18、L12 | 256×120×120 |
| L20 | C3k2 | L19 | 64×120×120 |
| L21 | Upsample ×2 | L20 | 64×240×240 |
| L22 | Concat | L21、L11 | 128×240×240 |
| L23 | C3k2 | L22 | 32×240×240 |
| L24 | Conv | L23 | 32×120×120 |
| L25 | Concat | L24、L20 | 96×120×120 |
| L26 | C3k2 | L25 | 64×120×120 |
| L27 | Conv | L26 | 64×60×60 |
| L28 | Concat | L27、L17 | 192×60×60 |
| L29 | C3k2 | L28 | 128×60×60 |
| L30 | Conv | L29 | 128×30×30 |
| L31 | Concat | L30、L14 | 384×30×30 |
| L32 | C3k2 | L31 | 256×30×30 |
| L33 | Detect | L23、L26、L29、L32 | stride 4、8、16、32 |

### 权重迁移与复杂度

官方 YOLO26n 的层映射为 `0–10 → 0–10`、`11–16 → 15–20`、`17 → 27`、`19 → 29`、`20 → 30`、`22 → 32`。Detect 为 `23 → 33`，两套检测分支均按步幅将源索引 0、1、2 对应到目标索引 1、2、3。

迁移了 588 个目标张量，其中 468 个来自主干和颈部，Detect 回归分支 84 个、分类分支 36 个。322 个目标张量保留初始化，其中 202 个未配置映射、102 个形状不兼容、18 个属于不兼容 BN 的计数器。L11–L14 的 8 个参数张量全部独立初始化。

| 模型 | 参数量 | GFLOPs @ 960×960 |
|---|---:|---:|
| YOLO26n + P2 | 2,516,504 | 16.9596 |
| YOLO26n + P2 + LFP | 2,516,900 | 17.0769 |
| 增量 | 396 | 0.1173 |

GFLOPs 使用 PyTorch Profiler 对 batch=1 的完整 960×960 输入前向计数，覆盖卷积、矩阵乘法及 profiler 支持的逐元素算子。Ultralytics 默认 `get_flops` 使用 THOP 和步幅外推，本模型在该口径下为 16.8890 GFLOPs。

Ultralytics 8.4.101 下验证了小波重建、PyWavelets 子带对照、CPU AMP、四层 LFP 梯度、960×960 四尺度前向、检查点重载和训练初始化后的官方权重一致性。本地没有 CUDA 设备，CUDA AMP 测试跳过。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_lfp.yaml

python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_lfp/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml \
  --split val
```

## 6. Baseline + LFP

`baseline_lfp.yaml` 以官方 YOLO26n 三尺度模型为底图，在 L4、L6、L10 通向 Neck 的支路上各加入一个独立 LFP。L13 同时供 FPN 上采样和 PAN 的 P5 拼接使用。现有 Haar 分解、gate 0.5 和可学习的初始 sigma 1.0 原样复用。Detect 的两套分类分支保持 64 通道中间宽度。

### Baseline + LFP 层索引

下表使用 960×960 输入，形状省略 batch 维。

| 层 | 模块 | 输入 | 输出 C×H×W |
|---:|---|---|---|
| L0 | Conv | 图像 | 16×480×480 |
| L1 | Conv | L0 | 32×240×240 |
| L2 | C3k2 | L1 | 64×240×240 |
| L3 | Conv | L2 | 64×120×120 |
| L4 | C3k2 | L3 | 128×120×120 |
| L5 | Conv | L4 | 128×60×60 |
| L6 | C3k2 | L5 | 128×60×60 |
| L7 | Conv | L6 | 256×30×30 |
| L8 | C3k2 | L7 | 256×30×30 |
| L9 | SPPF | L8 | 256×30×30 |
| L10 | C2PSA | L9 | 256×30×30 |
| L11 | LFP | L4 | 128×120×120 |
| L12 | LFP | L6 | 128×60×60 |
| L13 | LFP | L10 | 256×30×30 |
| L14 | Upsample ×2 | L13 | 256×60×60 |
| L15 | Concat | L14、L12 | 384×60×60 |
| L16 | C3k2 | L15 | 128×60×60 |
| L17 | Upsample ×2 | L16 | 128×120×120 |
| L18 | Concat | L17、L11 | 256×120×120 |
| L19 | C3k2 | L18 | 64×120×120 |
| L20 | Conv | L19 | 64×60×60 |
| L21 | Concat | L20、L16 | 192×60×60 |
| L22 | C3k2 | L21 | 128×60×60 |
| L23 | Conv | L22 | 128×30×30 |
| L24 | Concat | L23、L13 | 384×30×30 |
| L25 | C3k2 | L24 | 256×30×30 |
| L26 | Detect | L19、L22、L25 | stride 8、16、32 |

### Baseline 默认加载对照

映射使用官方 `yolo26n.pt`。L0–L10 原位对应，L11–L22 对应 L14–L25，Detect 从 L23 对应 L26。One-to-many 和 one-to-one 都按 P3、P4、P5 原位对应。588 个目标张量逐项与源权重一致，包括 468 个主干和颈部张量、84 个回归分支张量及 36 个分类分支张量。126 个目标张量保留初始化，其中 102 个形状不兼容、18 个属于宽度不同的分类 BN 计数器，6 个属于新 LFP。

| Ultralytics | Baseline 默认加载宽度 | 默认加载与官方权重一致的张量 | 两种加载共同继承且数值一致 |
|---|---:|---:|---:|
| 8.4.101 | 64 | 606 | 588 |
| 8.4.230 | 80 | 696 | 588 |

8.4.101 默认加载额外复制 18 个分类 BN 计数器。这份 checkpoint 中这些计数器均为 0，与显式映射保留的初始值相同。对齐层名后，实际数值差异集中在 24 个重新初始化的分类卷积权重，涉及隐藏层和输出层。在 8.4.230 中，默认加载将三分类 Baseline 的隐藏宽度扩为 80，以复用更多 COCO 分类参数。显式映射在两个版本均保持 64 通道。

| 8.4.101 模型 | 参数量 | GFLOPs @ 960×960 |
|---|---:|---:|
| 三分类 Baseline | 2,504,970 | 13.2747 |
| Baseline + LFP | 2,505,267 | 13.3219 |
| 增量 | 297 | 0.0472 |

GFLOPs 来自 PyTorch Profiler 对单张 960×960 输入的完整前向，覆盖 profiler 支持的逐元素算子、卷积与矩阵乘法。Ultralytics 的默认 THOP 口径下，Baseline + LFP 为 12.9924 GFLOPs。

实验沿用 Baseline 数据和训练参数，显式设置 `seed=0` 和 `deterministic=true`。首次运行写入 `outputs/yolo/runs/baseline_lfp`，同名目录已存在时会另建目录。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/baseline_lfp.yaml
```
