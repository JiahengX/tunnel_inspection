# YOLO Detector 改动计划（供 Codex 参考）

## 当前目标

目前计划围绕现有 `yolo_detector` 模块，对 YOLO26 做几项针对隧道病害检测的改动。

当前主要检测类别：

- Crack
- Spalling
- Water stain

主要问题：

- 深色水管等背景结构容易被误识别为 Water stain；
- Crack / 小面积 Spalling 容易漏检；
- 不同病害的尺度和形态差异较大；
- Crack 具有明显的细长、弯曲结构。

---

## 计划尝试的 5 个改动

### 1. Partial-set / Hard Negative

目的：减少水管等背景结构被误识别为 Water stain。

可能的实现方式：

- 将 Pipe / 易混淆背景作为额外训练类别加入训练；
- 或加入只包含水管等干扰物、但没有病害标注的 hard-negative 图片；
- 训练时允许类别集合比最终测试/部署时更多。

这一部分主要属于 **数据集设计 / 数据准备**，不是网络结构修改。

---

### 2. P2 Detection Head

目的：增强小目标检测能力，主要针对小 Crack 和小面积 Spalling。

计划在 YOLO26 原有 P3 / P4 / P5 多尺度检测基础上增加 P2 高分辨率检测分支。

这一部分主要属于 **YOLO Neck / Head 拓扑修改**，预计以模型 YAML 配置修改为主。

---

### 3. ASPP

目的：增强多尺度上下文信息，提高不同尺度病害的特征提取能力。

计划尝试引入 ASPP（Atrous Spatial Pyramid Pooling），通过不同 dilation rate 的空洞卷积获得不同尺度的感受野，再进行特征融合。

这一部分属于 **自定义模型模块**。

---

### 4. Curriculum Learning

目的：让模型按照样本难度逐步学习，而不是从训练开始就完全随机混合所有样本。

可能结合现有的：

- class；
- object size；
- hard / easy sample；

进行分阶段采样，例如先较容易 / 较大的病害，再逐渐增加 small / hard samples。

这一部分主要属于 **训练策略 / sampling strategy**，不是模型结构修改。

---

### 5. Strip Conv / Snake Conv

目的：增强 Crack 这类细长、弯曲目标的特征提取能力。

计划尝试：

- 长条卷积（如 `1×k`、`k×1`）；
- 或 Dynamic Snake Convolution 一类适合细长结构的卷积模块。

这一部分属于 **自定义模型模块**，主要针对 Crack。

---

## 当前目录结构

目前 `yolo_detector` 大致为：

```text
yolo_detector/
├── __pycache__/
├── augmentation/
├── configs/
│   └── yolo.yaml
├── datasets/
├── outputs/
├── sampling/
├── scripts/
├── weights/
├── yolo/
├── __init__.py
└── README.md
```

---

## 希望 Codex 完成的事情

请先检查当前 `yolo_detector` 内部已有代码和文件职责，再基于现有结构推荐一个合理的目录结构。

要求：

1. 尽量基于现有项目重构，不要为了形式过度拆分；
2. 区分：
   - 数据处理；
   - 模型结构；
   - 自定义模块；
   - sampling / training strategy；
   - model / dataset / training configs；
   - train / evaluate scripts；
3. P2、ASPP、Curriculum Learning、Partial-set、Strip/Snake Conv 后续最好可以独立启用或关闭，方便做 ablation experiments；
4. 尽量避免为每个实验单独复制一份训练脚本；
5. 如果 YOLO26 当前是通过 YAML 构建模型，请优先考虑继续沿用 YAML + module registration 的方式；
6. 请输出：
   - 推荐的最终文件结构树；
   - 每个新增目录 / 文件的职责；
   - 当前已有文件应该迁移到哪里；
   - 哪些目录暂时没有必要创建。
