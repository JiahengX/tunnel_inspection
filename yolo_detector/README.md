# YOLO Detector

Independent YOLO detector module for tunnel defects.

## Structure

```text
yolo_detector/
├── configs/yolo.yaml
├── weights/
├── datasets/
├── yolo/
├── scripts/
└── outputs/
```

## Commands

Train:

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/yolo.yaml
```

Predict:

```bash
python yolo_detector/scripts/predict.py --input data/original_data --output_dir yolo_detector/outputs/results
```

Evaluate:

```bash
python yolo_detector/scripts/evaluate.py --config yolo_detector/configs/yolo.yaml
```
