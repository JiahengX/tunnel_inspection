# YOLO Detector

Independent YOLO detector module for tunnel defects.

## Structure

```text
yolo_detector/
├── configs/
│   ├── experiments/baseline.yaml
│   ├── datasets/tunnel_3class.yaml
│   └── predict.yaml
├── weights/
├── datasets/
├── yolo/
├── scripts/
└── outputs/
```

## Commands

Train:

```bash
python yolo_detector/scripts/train.py
```

`scripts/train.py` uses `configs/experiments/baseline.yaml` by default. Existing CLI
overrides such as `--epochs`, `--batch`, `--imgsz`, and `--data` take precedence over
the experiment config.

Predict:

```bash
python yolo_detector/scripts/predict.py \
  --model outputs/yolo/runs/example/weights/best.pt \
  --input data/original_data \
  --output_dir yolo_detector/outputs/results
```

Evaluate:

```bash
python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/example/weights/best.pt \
  --data data/derived/yolo/augmented_4_nopipe/data.yaml
```
