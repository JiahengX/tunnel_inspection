# SAM1 Tunnel Defect Baseline Pipeline

请帮我在当前项目中实现一个 SAM1 baseline evaluation pipeline，用于隧道病害分割数据集。

目标是：

先建立原始 SAM1 baseline，分析其在 tunnel defect segmentation 上的 failure cases，为后续 adapter / decoder / prompt refinement 提供动机。

Codex 只负责生成代码文件，不运行实验。

---

# 1. 当前项目背景

已安装 Segment Anything 官方 repo，可直接 import：

from segment_anything import SamPredictor, sam_model_registry

checkpoint：

checkpoints/sam_vit_b_01ec64.pth

---

当前数据格式为 Labelme：

data/archive/original_data/
├── H1_0.jpg
├── H1_0.json
├── H1_1.jpg
├── H1_1.json
...

其中：

- .jpg = 原图
- .json = Labelme polygon annotation
- basename 一一对应

---

# 2. 只保留四类病害标签

只进行 tunnel defect segmentation。

保留：

DEFECT_LABELS = {
    "Crack",
    "Spalling",
    "Water stain"
}

其他 label 全部忽略。

---

# 3. 总体研究目标

完成：

1. 过滤三类病害
2. 统计标签分布
3. 绘制柱状图
4. 划分 train / val / test
5. 运行原始 SAM1 baseline
6. 比较 point prompt vs box prompt
7. 找 badcases
8. 分析 failure patterns

重点分析：

- thin elongated cracks
- fuzzy boundaries
- low-contrast defects
- small defect regions
- fragmented masks
- over-segmentation
- under-segmentation

---

# 4. 代码文件设计

只生成两个主要脚本。

scripts/
├── prepare_dataset.py
└── eval_sam1.py

---

# 5. prepare_dataset.py

作用：

完成数据准备。

---

## 5.1 输入

data/archive/original_data/

读取：

- *.jpg
- *.json

basename 对应。

---

## 5.2 标签过滤

只保留：

Crack  
Spalling  
Water stain  

规则：

- 如果 shape 的 label 不在 DEFECT_LABELS 中 → ignore
- 如果一张图没有任何有效 defect → 不加入 split
- 每个 polygon = 一个 defect instance

---

## 5.3 标签统计

统计：

### instance-level

每类病害的 polygon 数量。

### image-level

每类病害出现在哪些图中。

保存：

outputs/dataset_stats/label_distribution.csv

字段建议：

- class_name
- instance_count
- image_count
- ratio

---

## 5.4 柱状图

绘制：

每类病害数量柱状图。

保存：

outputs/dataset_stats/label_distribution.png

---

## 5.5 数据划分（8:1:1）

按 image-level 划分。

不能把同一张图片拆到不同 split。

比例：

- train = 80%
- val = 10%
- test = 10%

要求：

尽量保持四类病害比例一致。

使用：

lightweight greedy stratified split

思路：

1. 统计每张图的 class count vector
2. rare class 优先
3. 贪心分配到当前最缺该类的 split

保证：

- 可复现
- 使用 random seed

---

## 5.6 输出

data/derived/sam/splits/
├── train.txt
├── val.txt
└── test.txt

txt 中只保存 basename：

H1_0  
H1_1  
H1_7

不带扩展名。

---

## 5.7 命令行参数

支持：

--data_dir  
默认：data/archive/original_data

--output_split_dir  
默认：data/derived/sam/splits

--output_stats_dir  
默认：outputs/dataset_stats

--seed  
默认：42

--train_ratio  
默认：0.8

--val_ratio  
默认：0.1

--test_ratio  
默认：0.1

---

# 6. eval_sam1.py

作用：

运行原始 SAM1 baseline。

支持：

- point prompt
- box prompt

不做训练。

不改模型。

---

## 6.1 输入

根据：

split_file

读取：

train / val / test 中指定的一批图片。

例如：

data/archive/splits/val.txt

---

## 6.2 JSON 解析

读取：

Labelme json 中的 shapes。

只保留：

DEFECT_LABELS 中的 polygon。

每个 polygon = 一个 defect instance。

提取：

- image_name
- json_name
- instance_id
- class_name
- polygon_points
- bbox
- area

---

## 6.3 Box Prompt（直接从 polygon 生成）

直接根据 polygon points：

- x_min
- y_min
- x_max
- y_max

生成：

box = [x1, y1, x2, y2]

---

## 6.4 Polygon → GT Mask

将 polygon rasterize 成 pixel-level GT mask。

使用：

cv2.fillPoly()

生成：

gt_mask.shape = (H, W)

规则：

- foreground = 1
- background = 0
- 空 mask → skip

GT mask 用于：

- Point Prompt
- IoU
- Dice
- Visualization

---

## 6.5 Point Prompt（Oracle Prompt）

从 GT mask 内部生成最优正样本点。

方法：

distance transform。

取：

距离边界最远的内部点。

生成：

point_coords = np.array([[x, y]])
point_labels = np.array([1])

---

## 6.6 SAM1 推理

加载：

sam = sam_model_registry[model_type](checkpoint=checkpoint)
sam.to(device)
predictor = SamPredictor(sam)

每张图：

只调用一次：

predictor.set_image(image)

避免重复 image encoder。

---

### Point Prompt

predictor.predict(
    point_coords=...,
    point_labels=...,
    multimask_output=True
)

### Box Prompt

predictor.predict(
    box=...,
    multimask_output=True
)

返回：

- masks
- scores
- logits

取：

score 最大的 mask。

best_idx = np.argmax(scores)
pred_mask = masks[best_idx]

---

## 6.7 指标

计算：

### IoU

intersection / union

### Dice

2 * intersection / (pred + gt)

---

## 6.8 保存 results.csv

路径：

output_dir/results.csv

保存所有 instance。

字段建议：

- image_name
- json_name
- instance_id
- class_name
- prompt_type
- iou
- dice
- sam_score
- area
- bbox

---

## 6.9 保存 badcases.csv

从：

results.csv

按 IoU 升序。

取：

badcase_topk

默认：

50

路径：

output_dir/badcases.csv

字段与 results.csv 保持一致。

用于：

failure analysis。

---

## 6.10 可视化

如果：

--save_vis

保存：

output_dir/visualizations/

叠加：

- 原图
- GT mask（绿色半透明）
- Pred mask（红色半透明）
- point 或 box prompt

文件名：

image_name_inst{instance_id}_{class_name}_iou{iou:.3f}.png

---

## 6.11 命令行参数

支持：

--data_dir  
默认：data/archive/original_data

--split_file  
train.txt / val.txt / test.txt

--checkpoint  
默认：checkpoints/sam_vit_b_01ec64.pth

--model_type  
默认：vit_b

--prompt_type  
支持：
- point
- box

--output_dir  
输出目录

--device  
默认：cuda

--save_vis  
是否保存可视化

--badcase_topk  
默认：50

---

# 7. 实验流程

以下实验由我手动在服务器 / Jupyter 中运行。

Codex 不运行实验。

---

## Step 1. 数据准备

python sam_defect/scripts/prepare_dataset.py --data_dir data/archive/original_data --seed 42

重新生成的划分写入 `data/derived/sam/splits`。下文的评估命令使用归档划分复现既有实验。

输出：

- train.txt
- val.txt
- test.txt
- label_distribution.csv
- label_distribution.png

---

## Step 2. 在 val 上跑 SAM1 point baseline

python sam_defect/scripts/eval_sam1.py --split_file data/archive/splits/val.txt --prompt_type point --output_dir outputs/sam1_val_point --save_vis

目标：

- 建立 point baseline
- 看 point prompt 下的 failure cases

---

## Step 3. 在 val 上跑 SAM1 box baseline

python sam_defect/scripts/eval_sam1.py --split_file data/archive/splits/val.txt --prompt_type box --output_dir outputs/sam1_val_box --save_vis

目标：

- 建立 box baseline
- 对比 point vs box

---

## Step 4. 在 val 上做 badcase analysis

分析：

- thin elongated cracks
- fuzzy boundaries
- low-contrast defects
- small defect regions
- fragmented masks
- over-segmentation
- under-segmentation

目标：

形成论文动机。

---

## Step 5. 在 test 上保存最终 SAM1 baseline

test 不参与方法设计。

Point:

python sam_defect/scripts/eval_sam1.py --split_file data/archive/splits/test.txt --prompt_type point --output_dir outputs/sam1_test_point

Box:

python sam_defect/scripts/eval_sam1.py --split_file data/archive/splits/test.txt --prompt_type box --output_dir outputs/sam1_test_box

目标：

保存原始 SAM1 baseline test result。

后续改进模型必须在同一个 test set 对比。

---

# 8. Train / Val / Test 职责

Train：

后续如果做 adapter / decoder 才使用。

当前 baseline 不训练。

---

Val：

用于：

- baseline
- badcase
- prompt comparison
- failure diagnosis

可反复查看。

---

Test：

只用于：

最终 baseline 保存。

不用于调参。

不用于方法设计。

---

# 9. 代码要求

使用：

- pathlib
- clear function split
- warning 处理缺失文件
- mask 空跳过
- 结构清晰
- 可扩展

Codex 只生成代码，不运行实验。代码要简洁，注释要详细但不啰嗦，格式简洁，要参考以可以提交到顶级开源项目的pr的那种代码格式写，不要有过多的无效if else测试，也不要打印一些没有意义的语句，保持简洁高效，通俗易懂
