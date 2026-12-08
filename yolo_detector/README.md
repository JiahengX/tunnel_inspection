# YOLO Detector

Independent YOLO detector module for tunnel defects.

## Prepare the dataset

Run from the repository root:

```bash
python yolo_detector/scripts/prepare_dataset.py
python yolo_detector/scripts/prepare_augmented.py
python yolo_detector/scripts/validate_augmented_dataset.py
```

Conversion reads LabelMe annotations from `data/current/data` and the existing
`train.txt`, `val.txt`, and `test.txt` from `data/current/splits`. It writes
`data/derived/yolo/original` with class IDs 0 (Crack), 1 (Spalling), and 2
(Water stain). Original images are linked by default.

Augmentation writes `data/derived/yolo/augmented` and adds samples only to the
training split. The defaults use seed 42, targets of 900 Crack and 700 Spalling
instances, and zero mosaics. Training and evaluation use
`data/derived/yolo/augmented/data.yaml` by default.

## Commands

Train:

```bash
python yolo_detector/scripts/train.py
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_lfp.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_lfp_3scale.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/baseline_lfp.yaml
```

`scripts/train.py` uses `configs/experiments/baseline.yaml` by default. CLI
overrides such as `--epochs`, `--batch`, `--imgsz`, and `--data` take precedence over
the experiment config.

The mapped P2 experiment expects the [official YOLO26n checkpoint](https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26n.pt)
at `checkpoints/weights/yolo26n.pt`. It uses the P2 model and training settings
with explicit transfer rules in `weight_mapping`. The training model is
initialized from those rules, and the run saves `weight_mapping.json` alongside
`metadata.json`. The mapped CLI run uses one training device and creates a new
run directory if `p2_mapped` already exists.

The LFP experiment uses the same pretrained checkpoint and training settings
with four independent Haar-based purification layers. Use the project training
script to register the custom YAML layer. See the [LFP experiment notes](../docs/yolo26/yolo_detector_modification_plan.md#5-p2--lfp) for the full layer table and verification results.

`p2_lfp_3scale` retains all four Detect inputs and applies LFP only to the
P3–P5 laterals. It uses the raw P2 lateral from backbone layer L2.

Predict:

```bash
python yolo_detector/scripts/predict.py \
  --model outputs/yolo/runs/p2/weights/best.pt \
  --input data/current/data \
  --output_dir outputs/yolo/predict
```

Evaluate:

```bash
python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_mapped/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml
```
