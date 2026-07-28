# YOLO + SAM Pipeline

同步版本流程：

```text
image -> YOLO box -> box postprocess -> SAM box prompt -> masks/results
```

单图推理：

```bash
python pipeline/scripts/run_single.py --input path/to/image.jpg --output_dir pipeline/outputs/sync
```

文件夹推理：

```bash
python pipeline/scripts/run_folder.py --input_dir path/to/images --output_dir pipeline/outputs/sync
```

默认配置在 `pipeline/configs/pipeline.yaml`。

