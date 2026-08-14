# Vision Pipeline

同步版本流程：

```text
image -> YOLO box -> box postprocess -> SAM box prompt -> masks/results
```

单图推理：

```bash
python pipelines/vision/scripts/run_single.py --input path/to/image.jpg --output_dir outputs/vision/sync
```

文件夹推理：

```bash
python pipelines/vision/scripts/run_folder.py --input_dir data/original_data --split_file data/splits_9/val.txt --output_dir outputs/vision/sync
```

默认配置在 `pipelines/vision/configs/pipeline.yaml`。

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
