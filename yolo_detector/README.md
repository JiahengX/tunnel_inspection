# YOLO Detector

Independent YOLO detector module for tunnel defects.

## Structure

```text
yolo_detector/
├── configs/
│   ├── experiments/p2.yaml
│   ├── experiments/baseline.yaml
│   ├── models/yolo26_p2.yaml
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
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2.yaml
```

`scripts/train.py` uses `configs/experiments/baseline.yaml` by default. CLI
overrides such as `--epochs`, `--batch`, `--imgsz`, and `--data` take precedence over
the experiment config.

Predict:

```bash
python yolo_detector/scripts/predict.py \
  --model outputs/yolo/runs/e2_p2/weights/best.pt \
  --input data/original_data \
  --output_dir yolo_detector/outputs/results
```

Evaluate:

```bash
python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/e2_p2/weights/best.pt \
  --data data/derived/yolo/augmented_4_nopipe/data.yaml
```
