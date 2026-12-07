# Vision Pipeline

同步版本流程：

```text
image -> YOLO box/NMS -> same-class box merge -> box postprocess -> SAM box prompt -> masks/results
```

单图推理：

```bash
python pipelines/vision/scripts/run_single.py --input path/to/image.jpg --output_dir outputs/vision/sync
```

文件夹推理：

```bash
python pipelines/vision/scripts/run_folder.py --input_dir data/current/data --split_file data/current/splits/val.txt --output_dir outputs/vision/sync
```

默认配置在 `pipelines/vision/configs/pipeline.yaml`。

`box_merge` 只合并同类别的高确定性重复框：小框被大框包含的面积比例达到
`containment_threshold`，或两个框的 IoU 达到 `iou_threshold`。合并在 padding
之前完成，合并框取所有成员框的最外侧坐标，随后只向 SAM 提交一次。

原始 SAM、微调 Encoder 和 Decoder Adapter 使用独立权重路径：

```yaml
sam:
  checkpoint: checkpoints/sam_vit_b_01ec64.pth
  encoder_checkpoint: outputs/checkpoint/encoder_B/best_encoder.pt
  adapter_checkpoint: outputs/checkpoint/H2/best_adapter.pt
```

也可以直接从命令行覆盖：

```bash
python pipelines/vision/scripts/run_single.py --input path/to/image.jpg --output_dir outputs/vision/sync --encoder_checkpoint outputs/checkpoint/encoder_B/best_encoder.pt --adapter_checkpoint outputs/checkpoint/H2/best_adapter.pt
```

Adapter 的位置、层号和维度默认从微调 checkpoint 元数据中读取。旧 checkpoint
缺少元数据时，可使用 `--adapter_position`、`--adapter_layers`、
`--adapter_bottleneck_dim` 和 `--train_target` 显式指定。

报告生成和完整巡检入口分别位于 `pipelines/report/` 与 `pipelines/inspection/`。
