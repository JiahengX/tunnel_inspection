# Analyze SAM1 Baseline Results

请帮我在当前项目中新增一个结果分析脚本，用于分析 SAM1 baseline evaluation 的输出结果。

当前项目背景：

我已经跑完原始 SAM1 baseline，输出目录如下：

outputs/
├── original_sam1_eval/
│   ├── sam1_val_point/
│   │   ├── results.csv
│   │   └── badcases.csv
│   │
│   └── sam1_val_box/
│       ├── results.csv
│       └── badcases.csv
│
├── eval_decoder_v1/
│   └── box/
│       ├── results.csv
│       └── badcases.csv
│
├── analysis/
│   └── original_sam1/
│       ├── overall_metrics.csv
│       ├── class_metrics.csv
│       ├── badcase_stats.csv
│       ├── area_analysis.csv
│       └── *.png

其中：

results.csv 包含每个 defect instance 的评估结果。

字段包括：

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

badcases.csv 是 IoU 最低的若干实例，已经由 eval_sam1.py 生成，不需要重新筛选 badcase。

---

## 目标

写一个分析脚本，自动比较：

- point prompt vs box prompt
- overall metrics
- class-level metrics
- badcase distribution
- area vs IoU
- failure pattern hints

帮助分析：

SAM1 在 tunnel defect segmentation 上到底哪里失败。

---

## 1. 新建文件

sam_defect/scripts/analyze_results.py

---

## 2. 输入文件

读取：

- outputs/original_sam1_eval/sam1_val_point/results.csv
- outputs/original_sam1_eval/sam1_val_box/results.csv
- outputs/original_sam1_eval/sam1_val_point/badcases.csv
- outputs/original_sam1_eval/sam1_val_box/badcases.csv

对于 decoder v1，目前只有 box prompt 结果：

- outputs/eval_decoder_v1/box/results.csv
- outputs/eval_decoder_v1/box/badcases.csv

分析脚本需要允许只输入 box 结果。缺失 point 文件时打印 warning，并继续生成 box 相关统计。

---

## 3. Overall Metrics

分别统计 Point 和 Box 的整体指标。

统计内容：

Point：

- mean IoU
- mean Dice
- mean SAM score
- total instances

Box：

- mean IoU
- mean Dice
- mean SAM score
- total instances

输出表：

Prompt | Mean IoU | Mean Dice | Mean Score | Count

目标：

快速判断 point prompt 和 box prompt 的整体表现。

---

## 4. Class-Level & Badcase Analysis

基于：

- results.csv
- badcases.csv

做类别级分析。

---

### 4.1 Class-Level Metrics

基于 results.csv。

按 class_name 分组统计：

Point / Box 下：

- mean IoU
- mean Dice
- count

输出表：

Class | Point IoU | Box IoU | Point Dice | Box Dice | Count

重点类别：

- Crack
- Spalling
- Water stain

目标：

比较不同 defect class 在 point / box prompt 下的表现差异。

---

### 4.2 Best / Worst Class

基于 class-level metrics 自动找：

对于 Point Prompt：

- best class（mean IoU 最高）
- worst class（mean IoU 最低）

对于 Box Prompt：

- best class
- worst class

打印 summary。

目标：

快速判断哪类病害最容易分割，哪类病害最难分割。

---

### 4.3 Badcase Distribution & Severity

直接读取：

- outputs/sam1_val_point/badcases.csv
- outputs/sam1_val_box/badcases.csv

不重新筛选 badcase。

按 class_name 分组统计。

---

统计：

对于 Point：

- badcase_count
- badcase_share
- failure_rate
- mean_badcase_iou
- mean_badcase_dice

对于 Box：

- badcase_count
- badcase_share
- failure_rate
- mean_badcase_iou
- mean_badcase_dice

其中 badcase_share 是该 class 的 badcase 占所有 badcase 的比例，failure_rate 是该 class 的 badcase 占该 class 总数的比例

---

输出表：

| Class | point_badcase_count | point_badcase_share | point_failure_rate | point_mean_badcase_iou | point_mean_badcase_dice | box_badcase_count | box_badcase_share | box_failure_rate | box_mean_badcase_iou | box_mean_badcase_dice |

---

目标：

同时分析：

1. 哪类病害更容易进入 badcase
   （出现频率高）

2. 哪类病害失败更严重
   （IoU / Dice 更低）

---

方便后续和改进模型对比：

baseline:
Crack → IoU = 0.19

adapter:
Crack → IoU = 0.41

说明：

改进主要提升了 hardest class。

---

## 5. Area Analysis

基于 results.csv 分析 area 和 IoU 的关系。

area 指 GT mask 的 foreground pixel count，不是 bbox area。

将 area 分桶：

- small
- medium
- large

使用三分位数分桶。

统计每个 area bucket 下的：

- mean IoU
- mean Dice
- count

输出表：

Area Bucket | Mean IoU | Mean Dice | Count

目标：

分析 SAM1 是否更容易在 small defect regions 上失败。

---

## 6. Point vs Box Comparison

自动比较 point 和 box 的差异。

统计：

- IoU improvement = Box Mean IoU - Point Mean IoU
- Dice improvement = Box Mean Dice - Point Mean Dice
- SAM score improvement = Box Mean Score - Point Mean Score

输出简短 summary。

目标：

判断 box prompt 是否整体优于 point prompt。

---

## 7. 可视化

保存到：

outputs/analysis/original_sam1/

对于 decoder v1 单独保存到：

outputs/analysis/decoder_v1_box/

生成以下图表：

### 1. overall_prompt_comparison.png

内容：

point vs box 的 mean IoU / Dice 对比柱状图。

---

### 2. class_iou_comparison.png

内容：

三类病害在 point / box 下的 mean IoU 对比柱状图。

---

### 3. badcase_distribution.png

内容：

badcases 中各 class 的数量分布。

---

### 4. area_iou_analysis.png

内容：

不同 area bucket 下的 mean IoU。

---

## 8. Summary Report

自动打印简短结论。

例如：

- Box prompt outperforms point prompt on average IoU.
- Crack is the hardest class.
- Small defect regions show lower IoU.
- Water stain segmentation is relatively stable.

要求：

不需要复杂 NLP，只基于统计规则生成。

---

## 9. 命令行参数

支持：

--point_csv  
默认：outputs/original_sam1_eval/sam1_val_point/results.csv

--box_csv  
默认：outputs/original_sam1_eval/sam1_val_box/results.csv

--point_badcase_csv  
默认：outputs/original_sam1_eval/sam1_val_point/badcases.csv

--box_badcase_csv  
默认：outputs/original_sam1_eval/sam1_val_box/badcases.csv

--output_dir  
默认：outputs/analysis/original_sam1

原始 SAM1 baseline 分析命令：

```bash
python sam_defect/scripts/analyze_results.py --point_csv outputs/original_sam1_eval/sam1_val_point/results.csv --box_csv outputs/original_sam1_eval/sam1_val_box/results.csv --point_badcase_csv outputs/original_sam1_eval/sam1_val_point/badcases.csv --box_badcase_csv outputs/original_sam1_eval/sam1_val_box/badcases.csv --output_dir outputs/analysis/original_sam1
```

decoder v1 box-only 分析命令：

```bash
python sam_defect/scripts/analyze_results.py --point_csv outputs/eval_decoder_v1/point/results.csv --box_csv outputs/eval_decoder_v1/box/results.csv --point_badcase_csv outputs/eval_decoder_v1/point/badcases.csv --box_badcase_csv outputs/eval_decoder_v1/box/badcases.csv --output_dir outputs/analysis/decoder_v1_box
```

---

## 10. 技术要求

使用：

- pandas
- matplotlib
- pathlib

代码结构清晰。

建议函数：

- load_results()
- compute_overall_metrics()
- compute_class_metrics()
- compute_badcase_stats()
- compute_area_analysis()
- plot_overall_comparison()
- plot_class_comparison()
- plot_badcase_distribution()
- plot_area_iou_analysis()
- generate_summary()
- main()

注意：

- 缺失文件 warning
- 空 csv 处理
- 图表尽量简洁
- Codex 只生成脚本，不运行分析
