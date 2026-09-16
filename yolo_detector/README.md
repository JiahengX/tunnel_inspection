# YOLO Detector

Independent YOLO detector module for tunnel defects.

## Structure

```text
yolo_detector/
├── configs/
│   ├── experiments/baseline.yaml
│   ├── datasets/tunnel_3class.yaml
│   └── yolo.yaml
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
the experiment config. The legacy config remains available through
`--config yolo_detector/configs/yolo.yaml`.

Predict:

```bash
python yolo_detector/scripts/predict.py --input data/original_data --output_dir yolo_detector/outputs/results
```

Evaluate:

```bash
python yolo_detector/scripts/evaluate.py --config yolo_detector/configs/yolo.yaml
```
