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
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_snake_sfs.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_snake_sfs_p2_only.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_snake_sfs_p2_only_residual.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_3scale.yaml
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

`p2` is the historical experiment with Ultralytics' default weight loading.
It shares `yolo26_p2.yaml` with `p2_mapped`. Use `p2_mapped` or a validated
derivative as the reference for new P2 modules.

| Current experiment | Historical run directory under `outputs/yolo/runs` |
|---|---|
| `p2_mapped_lfp` | `p2_lfp` |
| `p2_mapped_lfp_3scale` | `p2_lfp_3scale` |

Training uses the current names for new runs. Evaluation, confidence sweeps,
and LFP analysis prefer a checkpoint at the requested path and fall back to
the matching historical directory when the requested checkpoint is absent.
Pass the historical path explicitly to select it when both versions exist.
Use the current experiment name as the sweep label to align plots and tables.

`p2_mapped_snake_sfs` replaces all three top-down FPN fusions with Snake-SFS.
`p2_mapped_snake_sfs_p2_only` replaces only P3→P2 and retains Upsample + Concat
at P5→P4 and P4→P3. Both use the same official checkpoint and training settings
as `p2_mapped` and write to separate run directories. See the
[network and validation notes](../docs/yolo26/yolo_detector_modification_plan.md#7-p2-mapped--snake-sfs).

`p2_mapped_snake_sfs_p2_only_residual` keeps all three original FPN fusions.
At P3→P2, it adds a projected Snake-SFS correction to the original Concat
before C3k2. The learnable scalar `alpha` starts at zero. Each run saves
`weight_mapping.json` at initialization and appends the live model's
one-based epoch and signed alpha to `residual_stats.csv` after each epoch.

The LFP experiment uses the same pretrained checkpoint and training settings
with four independent Haar-based purification layers. Use the project training
script to register the custom YAML layer. See the [LFP experiment notes](../docs/yolo26/yolo_detector_modification_plan.md#5-p2-mapped--lfp) for the full layer table and verification results.

`p2_mapped_lfp_3scale` retains all four Detect inputs and applies LFP only to the
P3–P5 laterals. It uses the raw P2 lateral from backbone layer L2.

Predict:

```bash
python yolo_detector/scripts/predict.py \
  --model outputs/yolo/runs/p2_mapped/weights/best.pt \
  --input data/current/data \
  --output_dir outputs/yolo/predict
```

Evaluate:

```bash
python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_mapped/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml
```

## Recall-oriented confidence sweep

```bash
python yolo_detector/scripts/eval_conf_sweep.py \
  --model baseline baseline/weights/best.pt \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_lfp_3scale p2_mapped_lfp_3scale/weights/best.pt \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fp-budget 20
```

The existing `--model-a`, `--label-a`, `--model-b`, and `--label-b` flags
still work. Relative checkpoint paths resolve against `--models-root`.
The default input is the augmented validation split at 960 pixels. Native
validation runs once per distinct checkpoint and inference configuration at
`--conf-floor` (default `0.001`). The compressed cache stores post-NMS
detections. Keep requested thresholds at or above the cache floor.

- `metrics.csv` includes macro and micro Recall and F2, GT Coverage, and FP counts.
  The confusion matrix matches same-class boxes one-to-one by descending IoU,
  then attributes wrong-class matches among the remaining boxes. The confidence
  rule is `score > threshold`. The GT matching IoU defaults to 0.5 and is
  independent of `--nms-iou`. Total FP adds wrong-class matches to the
  background column, which includes unmatched duplicate detections.
- `recall_at_fp_budget.csv` uses all observed score boundaries to find the best
  micro Recall at or below a total-FP or FP-per-image budget. It reports the
  selected threshold and class-wise Recall at that operating point.
- `size_buckets.csv` reports Recall and GT Coverage from GT box sizes in resized
  evaluation coordinates. The default boundaries are 32 and 96 pixels for the
  square root of box area. GT Coverage is the fraction of ground-truth boxes
  overlapped by any retained prediction at `--match-iou`, regardless of class.
  A size bucket without GT has empty Recall and coverage values.
- `confusion_matrices.json` records the exact count matrix for each threshold.
  mAP uses Ultralytics' native AP matching on the retained detections.

Reports go to `outputs/yolo/eval/sweep/<name>`. Repeated runs with the same
name use a separate directory. The shared prediction cache sits under the
output root, or at the path given by `--cache-dir`.

Compare P2 mapped and the three Snake-SFS variants on the same validation split:

```bash
python yolo_detector/scripts/eval_conf_sweep.py \
  --name snake_sfs_p2_residual_960 \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_snake_sfs p2_mapped_snake_sfs/weights/best.pt \
  --model p2_mapped_snake_sfs_p2_only p2_mapped_snake_sfs_p2_only/weights/best.pt \
  --model p2_mapped_snake_sfs_p2_only_residual p2_mapped_snake_sfs_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --batch 16 --device cuda:0 \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fp-budget 20
```

## Four-scale LFP and residual Snake-SFS

The fourth arm of the two-factor ablation adds a P3→P2 residual to
`p2_mapped_lfp`. L23 takes FPN P3 (L20), purified P2 (L11) and Concat
(L22). Compare small Crack recall and background false positives at equal
confidence, then compare recall at equal total FP budgets. The model transfers
588/942 tensors from official YOLO26n and has 2,612,589 parameters and 24.492
profiler GFLOPs at 960. See the [layer table and measurements](../docs/yolo26/yolo_detector_modification_plan.md#9-四尺度-lfp-与-p2-残差蛇形采样).
Run the sweep once all four checkpoints are available.

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_snake_sfs_p2_only_residual.yaml
```

```bash
python yolo_detector/scripts/eval_conf_sweep.py \
  --name lfp_residual_factorial_960 \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_lfp p2_mapped_lfp/weights/best.pt \
  --model p2_mapped_snake_sfs_p2_only_residual p2_mapped_snake_sfs_p2_only_residual/weights/best.pt \
  --model p2_mapped_lfp_snake_sfs_p2_only_residual p2_mapped_lfp_snake_sfs_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --batch 16 --device cuda:0 \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fp-budget 20
```

## Dynamic mixed SFS

`p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual` changes only L23 of the four-scale LFP residual experiment. A zero-initialized spatial router on L11 softly weights four Snake and four Spiral heads before their shared output projection. See [geometry, weight mapping, costs and validation](../docs/yolo26/yolo_detector_modification_plan.md#10-p2-残差动态混合采样).

Run from the repository root. Check `residual_stats.csv` and `router_stats.csv` alongside the checkpoint. Run the sweep after all four models have trained.

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual.yaml

python yolo_detector/scripts/eval_conf_sweep.py \
  --name dynamic_mixed_sfs_960 \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_lfp p2_mapped_lfp/weights/best.pt \
  --model lfp_snake p2_mapped_lfp_snake_sfs_p2_only_residual/weights/best.pt \
  --model lfp_dynamic p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --batch 16 --device cuda:0 \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fp-budget 20

python yolo_detector/scripts/analyze_mixed_router.py \
  --model outputs/yolo/runs/p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --device cuda:0
```

The analysis uses the entire split and saves region and per-image CSV files, settings, heatmaps and overlays under `outputs/yolo/analysis/p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/`. It reads original LabelMe polygons for the default dataset. Use `--mask-dir` for indexed PNG masks or JSON and `--visual-limit` to adjust the default 20 visualizations. Cross-class overlaps and padding are excluded. Box approximations are tagged in the output.


### 6 Snake + 2 Spiral ablation

The independent `p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual` experiment keeps eight heads and five points per head, using six Snake directions (0, 30, 60, 90, 120, 150 degrees) and two Spiral heads. Router gates still scale each group by twice its probability; the channel split is 48/16. The original 4:4 YAML and checkpoint format remain supported. Both head allocation and direction density change, so this is not an isolated head-count ablation.

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual.yaml

python yolo_detector/scripts/eval_conf_sweep.py --name mixed_6s2p_960 \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_lfp_snake_sfs_p2_only_residual p2_mapped_lfp_snake_sfs_p2_only_residual/weights/best.pt \
  --model p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/weights/best.pt \
  --model p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --batch 16 --device cuda:0 \
  --conf-floor 0.001 --threshold 0.001 --threshold 0.003 --threshold 0.005 --threshold 0.01 --threshold 0.03 --threshold 0.05 --threshold 0.1 --threshold 0.15 --threshold 0.2 --threshold 0.25 --threshold 0.3 --threshold 0.4 --threshold 0.5 \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fppi 3 --fppi 5 --fppi 10 --fp-budget 20

python yolo_detector/scripts/analyze_mixed_router.py \
  --model outputs/yolo/runs/p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual/weights/best.pt \
  --output-root outputs/yolo/analysis/p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --device cuda:0
```

## Final YOLO experiments

Run from the repository root with Ultralytics 8.4.101. The default four models are
`baseline`, `p2_mapped`, `p2_mapped_lfp` and
`p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual`.
Each uses `outputs/yolo/runs/<name>/weights/best.pt`. Historical `p2_lfp` paths
are resolved automatically. Each invocation creates a fresh directory under
`outputs/yolo/eval/final`. Settings include checkpoint SHA256, model YAML,
experiment config and available training snapshots. A missing snapshot limits
verification of historical training conditions. Check warnings before publication.

### 1. Router ablation on validation

```bash
python -m yolo_detector.scripts.final_experiments router --device cuda:0 --imgsz 960 --batch 16 --shuffle-seed 0
```

Dynamic measures the global per-position gate mean over validation batches after
warmup (including padded grid cells). Fixed Mean reuses it. Image Mean averages
each image separately. Spatial Shuffle applies one seeded permutation to both
channels of each image. Fixed Equal, Snake Only and Spiral Only use (0.5,0.5),
(1,0) and (0,1). All modes retain the 2× multiplier and 48/16 channel split.
No Residual temporarily zeros alpha. Both samplers still execute. The prediction
cache separates modes, splits, data fingerprints, checkpoint hashes, settings,
shuffle seeds and calibration values. See sweep.csv for additional working points.

### 2. Locked test evaluation

```bash
python -m yolo_detector.scripts.final_experiments test --device cuda:0 --imgsz 960 --batch 16
```

Optional six-model comparison (also accepted by benchmark):

```bash
python -m yolo_detector.scripts.final_experiments test --device cuda:0 --models \
  baseline p2_mapped p2_mapped_lfp \
  p2_mapped_lfp_snake_sfs_p2_only_residual \
  p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual \
  p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual
```

- metrics.csv gives P/R/F1/F2 at score > 0.15 and IoU ≥ 0.50. Macro averages
  classes, weighted uses GT support and micro pools counts. FP includes wrong
  classes and duplicates. confusion.csv and confusion.png use predicted rows.
- Standard AP and curves.png use native matching on all candidates above 0.001,
  with IoU 0.50 through 0.95 for mAP. Read overall mAP from the macro row.
  Curves are descriptive. Do not tune thresholds on test.
- sizes.csv gives GT, TP, FN, recall and coverage by class and overall.
  Boundaries are 32 and 96 resized pixels of square-root GT area.
- budgets.csv calibrates 0.1, 0.5 and 1 FP/image and 20 total FP on **val**.
  It reports recall and achieved FP/FPPI on the requested split using frozen
  validation thresholds. Test cost can exceed the validation budget. Both val
  and test must exist and have disjoint image paths. results.json mirrors CSV tables.

### 3. Benchmark

```bash
python -m yolo_detector.scripts.final_experiments benchmark --device cuda:0 --imgsz 960 --batch 1 --precision fp32 --warmup 50 --iterations 200
```

Use fp16 on CUDA for a separate run. Each scope times a full batch after setup
and warmup, synchronizing CUDA before and after each iteration. FPS counts images.
Forward uses preprocessed device tensors. End-to-end starts with the same decoded
validation images in RAM, includes preprocessing, transfer, inference and
postprocessing, and excludes disk access. Peak allocated CUDA MiB includes model
and resident tensors. CPU runs leave GPU fields empty. Parameters are counted
before fusion. Trainable parameters follow the default training freeze rule
(excluding fixed DFL), since exported checkpoints can clear requires_grad.
Single-image FP32 CPU profiler GFLOPs are partial. counted_ops shows coverage.
Router convolution and some Haar arithmetic are counted. DWT/IDWT rearrangement,
grid_sample interpolation, dynamic coordinate construction, cumulative offsets,
normalization, softmax and reductions are not fully represented.

### 4. Seed replication and summary

```bash
python -m yolo_detector.scripts.final_experiments seeds --seeds 0 1 2
# Only the next command launches training. It uses each experiment YAML's device and batch.
python -m yolo_detector.scripts.final_experiments seeds --seeds 0 1 2 --execute
# After training completes
python -m yolo_detector.scripts.final_experiments summary --seeds 0 1 2 --device cuda:0 --imgsz 960 --batch 16
```

The three default seed experiments exclude baseline. Seed 0 always reuses the
original run. Existing directories including incomplete runs are skipped.
New runs append _seed1 or _seed2 and retain the original mapping and training
settings. Summary requires all selected best.pt files and evaluates each on
the locked test protocol. Per-seed tables accompany aggregate.csv,
sizes_aggregate.csv and budgets_aggregate.csv with n, mean and sample standard
deviation. Missing values are omitted and n=1 has no standard deviation.

## R2 branch-aware 6S2P spatial routing

The last argument of L23 enables R2. Omission retains the original Query router
(R1), including old 4S4P checkpoints. After point-attention pooling, restore
the complete row-major grid across chunks and split 48 Snake and 16 Spiral
channels. Each group goes through a bias-free 1×1 convolution to 16 channels
and BN. Concatenate the descriptors, then use a bias-free 3×3 convolution
(32→16), BN, SiLU, a zero-initialized 1×1 convolution (16→2) and FP32 Softmax.
The 3×3 sees across chunk boundaries. No additional sampling pass or detached
branch input is needed. The two probabilities scale the original pooled groups
by twice their values before concatenation and the shared output projection.

At initialization both gates equal 0.5. With alpha zero only alpha receives
a nonzero residual-branch gradient initially. Once alpha moves, the router's
last convolution can learn. Gradients through its earlier layers require
nonzero final weights. The optimizer, losses, four LFP paths, sampling,
mapping and training schedule follow R1.

| 960×960, one image | R1 | R2 |
|---|---:|---:|
| Router parameters | 130 | 5,762 |
| Model parameters | 2,612,219 | 2,617,851 |
| Partial GFLOPs | 24.4503 | 25.0880 |
| Official tensors transferred | 588/946 | 588/964 |
| CPU peak RSS (MiB) | 1561.9 | 1902.0 |

Ultralytics 8.4.101 and PyTorch 2.9.1, FP32. Profiler counts are partial as
described under Benchmark. All 588 source/target pairs match. RSS is a single
independent-process measurement through first synthetic forward/backward,
sensitive to allocator state. At batch 16 the concatenated 32×240×240
descriptor alone takes 56.25 MiB in FP16 or 112.5 MiB in FP32. CUDA AMP,
training peak VRAM and OOM risk remain unverified.

### Design references

- [ASFF](https://arxiv.org/abs/1911.09516) and [ASFF class](https://github.com/GOATmessi8/ASFF/blob/master/models/network_blocks.py#L245-L303)
  motivated separate compression and joint spatial score prediction. Here
  both inputs already share resolution and the weighted channels stay separate.
- [SKNet](https://arxiv.org/abs/1903.06586) motivated Split, Fuse and Select.
  The supplied upstream URL was unavailable. A [Caffe mirror](https://github.com/qianrenjian/SKNet-2/blob/17dd7086d4959be0c8c6ccce52e4fd8187836770/models/sknet50.prototxt)
  shows global pooling, Softmax, Slice and Axpy. R2 retains spatial resolution.
- [BDRNet §3.3](https://www.mdpi.com/2072-4292/18/12/1987)
  discusses per-location routing across aligned features. No author code
  verified. R2 uses learned projections instead of channel mean/max descriptors.
- [DSCNet](https://arxiv.org/abs/2307.08388) and [DRIVE S3_DSCNet.py](https://github.com/YaoleiQi/DSCNet/blob/0e35b2b6ea748a5e8ce7557ea3e580b9951471d6/DSCNet_2D_opensource/Code/DRIVE/DSCNet/S3_DSCNet.py)
  illustrate concatenating standard and directional snake responses. R2
  routes two sampled feature groups without adding DSConv.

### Run from the repository root

Use val only for model selection. Compare standard mAP from candidates above
0.001, class recall, F2 at 0.15, FPPI and size buckets. Router statistics
and intervention differences help interpret detection results. The router
command takes one 6S2P run and applies all eight modes after Softmax or at
alpha. Omitting --models still selects R1. Use actual run directories if
training produced a suffixed name.

```bash
R1=p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual
R2=p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual

python yolo_detector/scripts/train.py --config "yolo_detector/configs/experiments/$R2.yaml"

python -m yolo_detector.scripts.final_experiments val --models "$R1" "$R2" --device cuda:0 --imgsz 960 --batch 16

python yolo_detector/scripts/analyze_mixed_router.py \
  --model "outputs/yolo/runs/$R2/weights/best.pt" \
  --output-root "outputs/yolo/analysis/$R2" \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --device cuda:0

python -m yolo_detector.scripts.final_experiments router --models "$R2" \
  --device cuda:0 --imgsz 960 --batch 16 --shuffle-seed 0
```

Optional validation sweep (its threshold-specific AP is diagnostic):

```bash
python yolo_detector/scripts/eval_conf_sweep.py \
  --model R1 "$R1/weights/best.pt" --model R2 "$R2/weights/best.pt" \
  --name r1_r2_val --split val --imgsz 960 --batch 16 --device cuda:0
```

## Val diagnostics

Run from the repository root with Ultralytics 8.4.101. Diagnostics read
`outputs/yolo/runs/<experiment>/weights/best.pt`. The defaults compare
`mixed62` and `r2` on the **entire val split**, with errors and features,
CPU FP32, square 960 LetterBox, batch 1, confidence > 0.15 and IoU ≥ 0.50.
Supply experiment YAML stems or these shortcuts.

| Shortcut | Experiment |
|---|---|
| baseline | baseline |
| p2 | p2_mapped |
| lfp | p2_mapped_lfp |
| snake | p2_mapped_lfp_snake_sfs_p2_only_residual |
| mixed44 | p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual |
| mixed62 | p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual |
| r2 | p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual |

For Snake without LFP use `p2_mapped_snake_sfs_p2_only_residual` or the
direct-fusion experiment stem. Select only models with available weights.

```bash
python yolo_detector/scripts/diagnose_model.py \
  --models baseline p2 lfp snake mixed44 mixed62 r2 \
  --tasks errors features --device cuda:0 --batch 1 --limit 8 --visual-limit 4

python yolo_detector/scripts/diagnose_model.py \
  --models snake mixed44 mixed62 r2 \
  --tasks sampling --device cuda:0 --batch 1 --limit 4

python yolo_detector/scripts/diagnose_model.py \
  --models mixed62 r2 --tasks parameters gradients \
  --device cuda:0 --batch 1 --offset 0 --limit 2
```

### Reproducible subsets and checkpoints

```bash
# Fixed-seed, category × size stratified subset
python yolo_detector/scripts/diagnose_model.py \
  --models mixed62 r2 --tasks features sampling --mask-dir data/current/data \
  --stratified --seed 42 --limit 12 --queries 3 --batch 1 --visual-limit 2 --device cuda:0

# Explicit trusted checkpoint paths. Use any saved epoch files in place of best/last.
RUN=outputs/yolo/runs/p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual
python yolo_detector/scripts/diagnose_model.py \
  --checkpoint best "$RUN/weights/best.pt" --checkpoint last "$RUN/weights/last.pt" \
  --tasks parameters features gradients --mask-dir data/current/data \
  --stratified --seed 42 --limit 3 --batch 1 --visual-limit 1 --device cuda:0

# Full validation comparison, no training
python yolo_detector/scripts/diagnose_model.py \
  --models mixed62 r2 --tasks errors features --batch 1 --device cuda:0
```

Use `--offset` and `--limit` after optional stratification. Without
`--stratified` the order follows the manifest. The seeded greedy sampler
prioritizes the least represented class × size tags, favoring rarer strata
and shuffling ties. A multi-label image increments all its tags once.
Empty images have their own stratum. Small/medium boundaries use 32 and
96 resized pixels of square-root GT box area. All models see identical
paths. Settings record selected tags and order. Stratification aims at
coverage and does not preserve natural split frequencies.

Zero limit selects all remaining val images. Keep gradient batches small.
Models run sequentially, full feature maps are offloaded to CPU for one
batch, and only compact CKA descriptors persist across models. Sampling
adds one forward pass per head per SFS layer per batch. Parameter-only
analysis uses CPU and requires no val images. Override `--data`, `--runs`,
`--output`, `--imgsz` or `--conf` as needed. Each invocation creates a fresh
`outputs/yolo/analysis/diagnostics/val-*/` directory. Start with `report.md`,
`settings.json` (checkpoint hashes, paths and configuration) and `results.json`.
Tables also have individual CSV files. Missing or undefined measurements are blank.
Repeated `--checkpoint LABEL PATH` flags use the actual file SHA256. They can
be combined with `--models` using unique labels. The first model is the
reference for `checkpoint_comparison.csv`, with matched layer means, counts
and deltas for parameter norms, energy and validation gradient statistics.
For different architectures check semantic correspondence before interpreting deltas.

### Reading diagnostics

- **Errors**. Indices refer to the selected subset. Comparison panels prioritize
  missed small cracks and false Water stain detections. Blue GT, green TP,
  red FP and orange FN. Box coordinates are in square input pixels. Matching
  reuses the sweep's one-to-one same-class greedy IoU order. For a miss, the
  confidence and IoU describe the highest-overlap same-class candidate above
  0.001, potentially below threshold or already matched. For an FP the
  reference is the highest-overlap GT of any class. Small means square root
  of resized GT area below 32 pixels. See errors.csv, focus.csv and performance.csv.
- **Features**. Original-size LabelMe polygons are required for features and
  sampling. The default augmented YAML uses `data/current/data`. Supply
  `--mask-dir` for an alternative directory of same-stem JSON files. With a
  custom dataset and no override, JSON is read beside the resolved image.
  Nearest-neighbor resizing follows centered LetterBox. Overlapping instances
  (even within a class) and padding are ignored. `regions.csv` records pixel
  counts. `features.csv` reports unscaled channel mean-square energy weighted
  by each class's fractional cell coverage, background, union and foreground
  to background ratio. Empty regions stay blank. Heatmaps use independent
  maxima and `*_shared.png` uses one scale per image, semantic stage and
  resolution across checkpoints. See `scales.csv` for both maxima. Router
  probabilities also retain the absolute 0–1 view. CKA uses pooled 16×16
  spatial samples. Correlations and color maxima use cells with over half
  valid area. Residual contribution uses full-map RMS(fused − base) /
  (RMS(base) + 1e−8).
- **Sampling**. For each class sample up to `--queries` centers (default 3)
  per interior and inner-edge band, plus background centers. The erosion
  radius is one query stride. Thin regions may lack interior centers and
  unavailable groups are skipped. `sampling.csv` summarizes each image,
  layer, query region and head. Mask hit rate counts any disease among
  valid points. Same-region rate counts the query class (or background).
  Distance uses unclipped offsets in input pixels. Outside rates use all
  points, distinguishing outside the square from outside the unpadded image.
  Only visual examples retain per-point `coordinates.csv` rows and one crop
  per zone. Set `--visual-limit 0` to suppress example files. Head metrics
  include Pearson on spatial RMS, linear CKA and flattened cosine on pooled
  pre-router features. Effective rank uses singular-value entropy per head
  and jointly over the matrix of flattened heads. In `performance.csv`,
  −1 is intact. Single-head ablation zeros the selected channels after routing
  before output projection. Other gates stay unchanged.
- **Parameters**. Groups are YAML layers, subdivided for SFS into shared
  operations, offsets, Router, residual projection and alpha where present.
  Norms and histograms include biases and BN parameters. SVD flattens every
  tensor with at least two dimensions along its first axis. Effective rank
  is exp(entropy of normalized singular values), zero for a zero matrix.
- **Gradients**. All gradients are **recomputed validation probes**, never
  historical training gradients. For a matching Ultralytics version and
  reliable zero-based saved epoch and training length, replay the native
  E2E scheduler once per prior epoch. Checkpoint train_args take precedence
  over the run snapshot. `schedules.csv` records versions, gains and branch
  weights. Stripped epoch (often −1 for best/last), unknown or mismatched
  versions, timed training or invalid length use `initial_probe_only` with
  the reason. Do not infer epochs from filenames or the last metrics row.
  Compare schedules before attributing gradient changes to model weights.
  `loss.csv` records positive anchor counts per class in Crack, Spalling,
  Water stain order for one-to-many and one-to-one. Both branches use the
  full-batch assignment. Classification VJPs split assigned-class BCE,
  other-class foreground negatives and background negatives. Box/DFL VJPs
  follow assigned foreground class. Combined norms use vector sums.
  `gradients.csv` includes RMS, norm relative to parameter norm and
  positive/regression norms divided by positive assignments summed across
  branches. A missing denominator yields a blank. `gradient_cosine.csv`
  excludes Detect. Detailed rows stream by batch, with combined summaries
  in JSON. Gradient analysis needs multiple VJPs, so start with batch 1
  and a small limit. BN remains in eval mode. No optimizer step, parameter
  update or checkpoint write is performed.

## Multi-resolution val evaluation

Run from the repository root with existing best.pt files under
`outputs/yolo/runs`. The default grid evaluates baseline, P2 mapped and
the 6S2P branch-aware R2 on all validation images at four resolutions.

```bash
python yolo_detector/scripts/eval_resolution.py \
  --models baseline p2_mapped r2 \
  --imgsz 960 1280 1536 1920 --batch 1 --device cuda:0
```

For a single-model comparison with extra confidence points, run

```bash
python yolo_detector/scripts/eval_resolution.py \
  --models r2 --resolutions 960 1920 --batch 1 --device cuda:0 \
  --threshold 0.001 --threshold 0.35
```

Use the same batch size for comparisons. Native rectangular validation may
pad batches differently. Input sizes must be multiples of 32. The script
requires exactly one H8_50.jpg in val. All three subsets reuse the same
predictions, without editing images, labels or split files.

Each invocation creates a fresh `outputs/yolo/eval/resolution/val-*/` report.
Prediction caches live under `prediction_cache/<imgsz>/` and are keyed by
checkpoint hash, dataset fingerprint, native arguments, version and observer
schema. Use `--runs`, `--data` or `--output` to override paths.

- `summary.csv` and `summary.json` give the fixed operating point (score > 0.15)
  for val, val excluding H8_50.jpg and that image alone. AP uses all native
  candidates at the 0.001 floor. Matching and NMS IoU are 0.5. Macro F2
  averages all three classes, weighted F2 uses GT counts. Undefined Coverage
  and small-crack Recall have empty cells. Class metrics follow the original
  sweep's zero-denominator convention.
- `sweep.csv` includes all original confidence thresholds. Compare the
  `sweep_map50` and `sweep_map50_95` columns with the threshold-truncated AP
  in eval_conf_sweep.py. `budgets.csv` maximizes micro Recall over all
  observed score boundaries at 1, 3, 5 and 10 total FP per image, including
  wrong-class predictions and duplicates. Each subset has its own budgets.
- `size_buckets.csv` fixes sqrt(box area) boundaries at 32 and 96 pixels
  using the native 960 GT sizes. Runs omitting 960 reconstruct sizes from
  the resized image dimensions before padding, subject to floating-point
  rounding at exact boundaries. Include 960 for direct reference values.
  Coverage counts a GT once if any active detection passes the given IoU
  (0.1, 0.3 or 0.5), either same-class or class-agnostic. One prediction
  may cover multiple GTs. Recall uses one-to-one matches.
- `sampling.csv` records the R2 Query nearest each GT center. Actual Snake
  and Spiral offsets include learned displacements, before boundary clipping.
  Mean and maximum Euclidean radii include every point and head in a group,
  including center points, without attention weighting. Input-pixel distances
  use the actual Key stride. Compare mean radius / sqrt(area) and maximum
  radius / short side across resolutions. `sampling_summary.csv` averages
  per-GT statistics by subset, branch, class and fixed bucket. These describe
  sampling geometry at box centers. See `sampling_trends.png` for class means.
- `per_image.csv`, `trends.png` and `case_*.jpg` show fixed-threshold errors.
  Rows in each grid follow model order, columns use ascending input sizes.
  H8_50.jpg is always included. `--examples 2` selects up to two additional
  cases per focus (small crack FN, water stain FP), prioritizing differences
  between runs. FN annotations may show the nearest overlapping same-class
  candidate below threshold. `settings.json` records hashes and cache paths.

## R2 sampling scale ablation

Run from the repository root. By default the script loads the existing
branch-aware R2 best.pt, validates all images at 960 with batch 1, and
evaluates the Cartesian product of four Snake and four Spiral scales.

```bash
python yolo_detector/scripts/eval_sampling_scale.py \
  --snake 1 0.75 0.5 0.25 --spiral 1 0.75 0.5 0.25 \
  --batch 1 --device cuda:0 --mask-dir data/current/data
```

For a smaller grid with additional confidence thresholds, run

```bash
python yolo_detector/scripts/eval_sampling_scale.py \
  --snake 1 0.5 --spiral 1 0.5 --threshold 0.02 --threshold 0.35 \
  --batch 1 --device cuda:0
```

Use positive finite scales. A temporary validation observer scales each
head's full Key-pixel offset after learned offsets are added and before
normalization and grid sampling. The (1,1) pair returns the original tensor.
Query centers, directions, head assignment, learned parameters and point
counts stay fixed. The branch-aware Router can respond to changed inputs.
Only the current validation batch's offsets are retained.

The confidence sweep includes 0.001, 0.003, 0.005 and all original sweep
thresholds. Matching, standard AP, FPPI budgets, strict confidence comparison,
960 size bins and the three H8_50.jpg subsets follow the resolution evaluation
above. The default output is `outputs/yolo/eval/sampling_scale/val-*/`.
`--output`, `--runs`, `--data` and `--mask-dir` override the respective
locations. The shared prediction cache key includes both scales, checkpoint
hash, validation manifest, LabelMe hashes, version and inference settings.

- `summary.csv` reports the fixed 0.15 point plus low-floor AP and independent
  FPPI budgets. See `sweep.csv`, `budgets.csv`, `size_buckets.csv`,
  `per_image.csv`, `summary.json` and `settings.json` for details.
- `sampling.csv` and `sampling_summary.csv` give per-GT and grouped results
  for the nearest Query to each box center. Compare actual radii in input
  pixels, radius relative to box size, mean post-softmax Router gates and
  same-class polygon hit rate, especially for Crack / small.
- `regions_per_image.csv` and `regions.csv` use every Query center inside
  each defect class. Gates are weighted by Query count, with additional
  background and all-valid rows. Hit rates pool sampling points equally,
  including Snake centers. A hit lands inside any polygon of the Query's
  class. GT-center rows use the GT class even if the center is on background.
  Coordinates map through rectangular LetterBox back to original LabelMe
  pixels. Overlapping target instances are ignored. Padding and out-of-image
  samples count as misses. Missing polygon files stop evaluation. Very thin
  objects may contain no Query centers, so compare both tables.
- `heatmaps_*.png` and `case_*.jpg` use Snake rows and Spiral columns.
  The case grids include H8_50 and prioritize changes in small-crack misses
  and water-stain false positives. Set `--examples` to vary extra cases.
- For metric M, `delta_*` is M(s,p) − M(1,1). `interaction_*` is
  M(s,p) − M(s,1) − M(1,p) + M(1,1). Missing controls or undefined Recall
  produce blank values. Multiply Recall differences by 100 for percentage
  points. Check small-crack GT and TP counts and both full and excluded-image
  subsets before interpreting a nonzero interaction. This contrast is
  descriptive and does not establish statistical significance.

## Fixed-scale R2 training

These two runs start from the official `checkpoints/weights/yolo26n.pt`
using the original R2 mapping (588 of 964 state tensors with Ultralytics
8.4.101). Both use the same four LFP laterals, 6 Snake and 2 Spiral heads,
branch-aware Router, zero-initialized residual alpha and four-scale Detect.

| Experiment | Snake scale | Spiral scale |
|---|---:|---:|
| Original R2 | 1.0 | 1.0 |
| r2_snake100_spiral025 | 1.0 | 0.25 |
| r2_snake050_spiral025 | 0.5 | 0.25 |

The last two L23 arguments in the new model YAMLs are `snake_scale` and
`spiral_scale`. Each multiplies the complete offset in Key pixels, including
the learned displacement, before normalization and bilinear sampling. Both
are fixed floats in training and inference. Older YAMLs and full checkpoints
default to 1.0 for each. When using a bare state dict, rebuild with the
matching model YAML because the scales are configuration, not tensors.

Run each command from the repository root on a single CUDA device with
the existing augmented dataset. Both use imgsz 960, batch 16, 100 epochs,
seed 0, 12 workers, auto optimizer, AMP and deterministic mode.

```bash
python yolo_detector/scripts/train.py \
  --config yolo_detector/configs/experiments/r2_snake100_spiral025.yaml

python yolo_detector/scripts/train.py \
  --config yolo_detector/configs/experiments/r2_snake050_spiral025.yaml
```

Each experiment has its own `outputs/yolo/runs/<experiment>/` with
`exist_ok: false`. Check `experiment.resolved.yaml`, `model.yaml`,
`weight_mapping.json`, `metadata.json`, `residual_stats.csv` and
`router_stats.csv`. Repeated launches can create suffixed run directories.
The following commands use the original unsuffixed runs.

Compare all three best.pt files on val at 960 with the same confidence
sweep, fixed 0.15 point, FPPI budgets, H8_50 subsets and per-model
sampling radii. The fixed scales are already active in each loaded model.

```bash
python yolo_detector/scripts/eval_resolution.py \
  --models r2 r2_snake100_spiral025 r2_snake050_spiral025 \
  --imgsz 960 --batch 1 --device cuda:0
```

For the standard final val tables and PR curves, run

```bash
python -m yolo_detector.scripts.final_experiments val \
  --models p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual \
           r2_snake100_spiral025 r2_snake050_spiral025 \
  --imgsz 960 --batch 1 --device cuda:0
```

The separate `eval_sampling_scale.py` command runs inference interventions
on the original R2 checkpoint. Use the commands above to measure the effect
of training each model with its fixed scales.

## R2 P2 self-sampling

`r2_p2_self_sampling` isolates the Key/Value source. At 960, L23 takes
`[11, 11, 22]` in Key/Value, Query, base order. Both feature inputs are
the same LFP P2 tensor (64 × 240 × 240) with separate learned projections.
L22 still concatenates upsampled L20 with L11 (128 × 240 × 240). The
zero-initialized residual alpha, four LFP layers, 6:2 branch-aware Router,
PAN and Detect are unchanged.

The original L20 Key has stride 8. L11 has stride 4. Both fixed offset
scales are 2.0, giving 2 × 4 = 1 × 8 input pixels per unscaled Key pixel.
This applies once to the complete vector, including learned offsets.
Spacing and the normal step limit stay at 1. With equal offset parameters
and Query features, normalized sampling locations agree, including on
rectangular inputs. Interpolation uses a different feature lattice and
the offsets can diverge after independent training. At initialization,
Snake radii are 16, 8, 0, 8, 16 pixels and Spiral radii are 8, 16, 24,
32, 40 pixels. Both the evaluator and diagnostic hooks use actual Key
dimensions. The denser Key/Value maps contain four times as many positions.

From the repository root, start a fresh run with official
`checkpoints/weights/yolo26n.pt`. This retains the original R2 configuration
(960, batch 16, 100 epochs, 12 workers, seed 0, auto optimizer, AMP,
deterministic). Both models have 2,617,851 parameters before fusion and
transfer 588/964 state tensors with Ultralytics 8.4.101.

```bash
python yolo_detector/scripts/train.py \
  --config yolo_detector/configs/experiments/r2_p2_self_sampling.yaml
```

The independent run under `outputs/yolo/runs/r2_p2_self_sampling/` saves
`experiment.resolved.yaml`, `model.yaml`, `weight_mapping.json`,
`residual_stats.csv`, `router_stats.csv` and checkpoints. Existing run
directories are protected by `exist_ok: false`.

Compare the four trained best.pt files on the same validation split.
Check small-crack Recall, GT counts, FPPI and sampled radii in the
resolution report. The second command diagnoses a stratified subset
using the original LabelMe masks.

```bash
python yolo_detector/scripts/eval_resolution.py \
  --models r2 r2_snake100_spiral025 r2_snake050_spiral025 r2_p2_self_sampling \
  --imgsz 960 --batch 1 --device cuda:0 \
  --threshold 0.001 --threshold 0.003 --threshold 0.005

python yolo_detector/scripts/diagnose_model.py \
  --models r2 r2_snake100_spiral025 r2_snake050_spiral025 r2_p2_self_sampling \
  --tasks errors features sampling --mask-dir data/current/data \
  --imgsz 960 --batch 1 --device cuda:0 --stratified --seed 42 \
  --limit 12 --queries 3 --visual-limit 2
```

## Confidence and detection complementarity

Run from the repository root after training the original branch-aware R2
and `r2_p2_self_sampling`. The script reads both best.pt files, checks
the model configurations and evaluates the full augmented val split.

```bash
python yolo_detector/scripts/analyze_confidence.py \
  --runs outputs/yolo/runs \
  --data data/derived/yolo/augmented/data.yaml \
  --cache-dir outputs/yolo/eval/resolution/prediction_cache/960 \
  --device cuda:0 --examples 8
```

Each report goes under `outputs/yolo/analysis/confidence/<timestamp>/`.
Package only the latest completed report, including annotated case images.
This command excludes native runs, prediction caches, checkpoints and datasets.

```bash
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path("outputs/yolo/analysis/confidence")
report = max(path.parent for path in root.glob("*/summary.md"))
archive = root / f"{report.name}.zip"
with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
    for path in sorted(report.iterdir()):
        if path.is_file() and path.suffix in {".csv", ".json", ".md", ".png", ".jpg"}:
            bundle.write(path, f"{report.name}/{path.name}")
print(archive)
PY
```

### Evaluation rules

- The cache is shared with `eval_resolution.py` at 960, batch 1, native
  confidence floor 0.001 and postprocessing IoU 0.5. A miss triggers one
  native val pass per missing checkpoint. `settings.json` records the
  checkpoint hashes, dataset fingerprint, cache hits, effective max_det
  (300 with Ultralytics 8.4.101 defaults) and images reaching the limit.
  All analyses use retained detections only. The floor, native selection
  and max_det may remove candidates. A missed GT cannot establish whether
  an internal proposal existed. No SAM segmentation performance is inferred.
- The matcher uses score > threshold, IoU ≥ 0.5, same-class one-to-one
  assignment in descending IoU order and the sweep tie rules. Each subset
  reuses native predictions. The report covers val, val excluding H8_50.jpg
  and H8_50.jpg alone. Single-image metrics can be unstable.
- `gt.csv` uses resolved image path plus zero-based reference GT index.
  Class and LetterBox box coordinates must agree after alignment. Per-GT
  best same-class confidence requires IoU ≥ 0.5 and is independent of
  assignment. Maximum IoU may come from any class. The matched prediction
  ID at each threshold is recorded separately. Box coordinates are in
  validation input pixels. Side length for size bins is sqrt(area) with
  cut points 32 and 96, using GT boxes for TPs and predicted boxes for FPs.
- `gt_errors.csv` attributes each GT at 0.15 in priority order. A TP wins,
  followed by an active same-class match taken by another GT, a same-class
  candidate only at lower confidence, then a wrong-class candidate at IoU
  ≥ 0.5. Remaining GTs with max IoU in [0.1, 0.5) are localization failures.
  Others lack an observed overlap ≥ 0.1. These are descriptive labels.
- `predictions.csv` has one row per active prediction per operating point
  (0.001 and 0.15). After TPs, an unmatched same-class overlap ≥ 0.5
  counts as a duplicate, then a wrong-class overlap ≥ 0.5 as a class error,
  then max IoU ≥ 0.1 as localization, otherwise background. All count as FP.
  `distributions.csv` contains means, percentiles and Pearson/Spearman
  correlations between confidence and maximum IoU with any GT (0 if none).
  Tied ranks are averaged. Constant inputs have blank correlations.
- `complementarity.csv` partitions GTs by class and size at 0.001, 0.003,
  0.005, 0.01, 0.03, 0.05, 0.10 and 0.15. Union Recall is a GT-aware
  Oracle upper bound for selecting those matches, not measured fusion
  performance. `exclusive_cracks.csv` lists all one-sided hits. Images show
  GT, the match and the highest-IoU overlapping retained candidate on the
  missed side, even below the operating threshold. The example limit applies
  per winning model, prioritizing small cracks then higher thresholds.
- `curves.csv` and `fppi.csv` use class-specific FP divided by all images
  in the subset. At each budget (0.1, 0.5, 1, 3, 5, 10), compare maximum
  achieved Recall without exceeding the budget. Equal scores enter together.
  Ties favor fewer FPs then higher thresholds. `thresholds.csv` searches
  class F2 on full val with the same tie rules (fallback 0.15 without GT).
  `joint.csv` re-applies all three cuts together and compares with 0.15.
  The thresholds are reused unchanged on both slices. These are validation
  estimates and must not be reported as independent test performance.
- `topk_per_image.csv` and `topk.csv` rank retained boxes stably by score
  at K = 5, 10, 20, 50, 100, 200. Global selection keeps up to K boxes.
  Per-class selection pools up to K from each class (up to 3K total,
  subject to max_det). Compare actual proposals per image when planning
  SAM cost. Class-agnostic coverage allows one box to cover multiple GTs.
  Same-class Recall re-matches the selected boxes one-to-one.

## R2 dual-source sampling

P2 Self improved crack Recall at some proposal and false-positive budgets
while overall performance fell. This experiment tests whether combining
P2 detail and P3 context inside L23 helps. The detection benefit is unknown.

| Run | Snake KV / scale | Spiral KV / scale | Query |
|---|---|---|---|
| R2 | L20 P3 / 1 | L20 P3 / 1 | L11 P2 |
| r2_p2_self_sampling | L11 P2 / 2 | L11 P2 / 2 | L11 P2 |
| r2_dual_source_sampling | L11 P2 / 2 | L20 P3 / 1 | L11 P2 |

At 960, L23 receives [L20, L11, L22]. Query is computed once from L11.
The **same** Key embedding (including BN), LayerNorm and Value projection
are called on P2 then P3. Training updates shared Key BN statistics on
both calls. The first six projected heads come from P2 (240×240), the
last two from P3 (120×120). Each uses five points. Full learned offsets
are scaled once and divided by that source's own width and height. Each
chunk runs two grid_sample calls with separate grids. The initial radii
in input pixels match R2. Snake follows 0/30/60/90/120/150 degrees.
The 48 and 16 aggregated channels enter the existing branch-aware Router.
The 2× gates, output modulation, projection, zero-initialized alpha,
original L22 Concat, four LFPs, PAN, Detect, assigner and loss are unchanged.

With Ultralytics 8.4.101, both original and dual R2 have 2,617,851
parameters before fusion and transfer 588/964 state tensors. CPU profiler
counts at 960, batch 1 were 25.09, 28.63 and 29.81 partial GFLOPs for
R2, P2 Self and Dual respectively. The profiler omits or undercounts
grid sampling, coordinate arithmetic, wavelet operations and normalization.
These numbers do not measure GPU latency or training memory.

### Test and train

From the repository root, supply the official pretrained file at
`checkpoints/weights/yolo26n.pt` for initialization tests and training.
The tests stop before optimization. Training uses SHA256 verification and
the original R2 mapping, seed 0, 100 epochs, 960, batch 16, 12 workers,
AMP, deterministic mode and auto optimizer. The independent output is
`outputs/yolo/runs/r2_dual_source_sampling/` with `exist_ok: false`.

```bash
python -m pytest -q tests/unit/test_yolo*.py
```

```bash
python yolo_detector/scripts/train.py \
  --config yolo_detector/configs/experiments/r2_dual_source_sampling.yaml
```

### Compare three trained checkpoints

Run the following blocks in one shell. Use a fresh comparison folder.

```bash
export COMPARE="outputs/yolo/analysis/dual-$(date +%Y%m%d-%H%M%S)"
R2=p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual
SELF=r2_p2_self_sampling
DUAL=r2_dual_source_sampling

python yolo_detector/scripts/eval_resolution.py \
  --models r2 "$SELF" "$DUAL" --imgsz 960 --batch 1 --device cuda:0 \
  --threshold 0.001 --threshold 0.003 --threshold 0.005 \
  --output "$COMPARE/eval"

python yolo_detector/scripts/analyze_confidence.py --include-dual \
  --device cuda:0 --cache-dir "$COMPARE/eval/prediction_cache/960" \
  --output "$COMPARE/confidence"

python -m yolo_detector.scripts.final_experiments benchmark \
  --models "$R2" "$SELF" "$DUAL" --imgsz 960 --batch 1 --device cuda:0 \
  --precision fp32 --output "$COMPARE/benchmark"
```

The evaluation reports native low-floor AP, F2, class FPPI budgets,
confidence sweep, GT-center radii and H8_50 subsets. In size_buckets.csv,
TPs inherit GT bins and FPs use predicted area, both at 960. An empty
precision cell indicates no predictions. The confidence script adds
class-specific FPPI budgets, Top-K, error attribution and distributions.
Without `--include-dual` it retains the original two-model analysis.
With the flag, complementarity.csv still compares the two controls.
three_way.csv partitions GTs into eight mutually exclusive outcomes.
three_way_gt.csv uses Y/N in R2, Self, Dual order at each threshold.
exclusive_cracks.csv and example images then require exactly one winner
among all three models. Oracle union Recall is an upper bound. Use the
measured Dual metrics to assess actual fusion.

```bash
python yolo_detector/scripts/diagnose_model.py \
  --models r2 "$SELF" "$DUAL" --tasks features sampling \
  --mask-dir data/current/data --queries 3 --visual-limit 2 \
  --imgsz 960 --batch 1 --device cuda:0 --output "$COMPARE/diagnostics"

for name in "$R2" "$SELF" "$DUAL"; do
  python yolo_detector/scripts/analyze_mixed_router.py \
    --model "outputs/yolo/runs/$name/weights/best.pt" \
    --mask-dir data/current/data --split val --imgsz 960 --device cuda:0 \
    --output-root "$COMPARE/router/$name"
done
python audit_snake_lfp.py > "$COMPARE/audit.txt"
```

Sampling diagnostics use each head's real KV width and height to convert
Key-pixel offsets to input coordinates. Hit rates are estimates from
seeded interior, boundary and background Queries. Router reports use
original-resolution pixels and include checkpoint alpha in settings.json.
Benchmark memory is peak allocated GPU memory during inference only.

### Package the comparison

The archive includes reports, visualizations and selected training records.
Prediction caches, datasets and weights are excluded.

```bash
python - <<'PY'
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(os.environ["COMPARE"])
assert root.is_dir()
runs = ("p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual",
        "r2_p2_self_sampling", "r2_dual_source_sampling")
archive = root.with_suffix(".zip")
with ZipFile(archive, "x", ZIP_DEFLATED) as bundle:
    for path in root.rglob("*"):
        if set(path.parts) & {"prediction_cache", "cache", "native", "weights"}:
            continue
        if path.is_file() and path.suffix in {".csv", ".json", ".md", ".png", ".jpg", ".txt"}:
            bundle.write(path, path.relative_to(root))
    for run in runs:
        for name in ("residual_stats.csv", "router_stats.csv", "weight_mapping.json",
                     "experiment.resolved.yaml", "model.yaml", "metadata.json", "results.csv"):
            path = Path("outputs/yolo/runs") / run / name
            if path.is_file():
                bundle.write(path, f"training/{run}/{name}")
print(archive)
PY
```

## Dual-Source BN and candidate diagnostics

从仓库根目录执行。默认使用三个已有实验的 `weights/best.pt`、原始三分类数据的完整 train 校准和增强数据的完整 val 评估。只做推理，模型处于 eval，固定 imgsz=960、batch=1、FP32、IoU=0.5、conf > 0.001。脚本检查实验结构及已有映射记录。每次在 `outputs/yolo/analysis/dual_source_diagnostics/<timestamp>-<随机后缀>/` 建新目录。

完整运行三个阶段，一条命令即可。默认包含原始 R2、P2 Self 和 Dual，Dual 同时运行四组 BN、2×2 联合验证及 A/C 无截断对照。

```bash
python yolo_detector/scripts/diagnose_candidate_cap.py --device cuda:0 \
  --runs outputs/yolo/runs --data data/derived/yolo/augmented/data.yaml \
  --calibration-data data/derived/yolo/original/data.yaml --seed 0
```

快速检查只需 Dual 权重。限制验证集时优先保留 H8_50，再按路径取图，结果只代表子集。CPU 使用 `--device cpu`。

```bash
python yolo_detector/scripts/diagnose_candidate_cap.py --device cuda:0 \
  --models r2_dual_source_sampling --calibration-limit 8 --val-limit 3 --seed 0
```

单独运行阶段一，四组均采用原生 300 上限。阶段二也可用 `--models r2 r2_p2_self_sampling` 只审计两个历史模型，此时无需校准。

```bash
python yolo_detector/scripts/diagnose_dual_bn.py --device cuda:0 --seed 0
python -m pytest -q tests/unit/test_yolo_dual_diagnostics.py
```

### 统计口径

- `bn/calibration.json` 记录样本顺序、指纹、seed、数量、momentum 和统计值。先检查 train 与两份数据配置的 val/test 路径及文件名无交集，再对排序后的训练列表按 seed 洗牌。校准使用确定性 960 方形 LetterBox，无在线增强。验证沿用原生矩形预处理。BN 估计含 padding，`channels.csv` 和 `features.csv` 同时给出全图和按特征格中心排除 padding 的统计。有效区域边缘仍可能受感受野影响。
- A 保留 checkpoint，B 从原统计量开始按每张图 P2 → P3 的顺序执行原 momentum 的 EMA，使用单次无偏方差。C 分尺度以 FP64 合并元素数、均值和离均差平方和，运行方差为 M2/(N−1)。D 只对目标 BN 使用当前调用的批统计，供诊断参考。均共享原 gamma/beta。逐通道描述方差为 M2/N。标准化差为均值差除以两方差均值加 eps 的平方根，方差比的分子分母均加 eps。比较 BN、LN、Value 的差异与 Router 熵、实际残差 RMS 比，不能从 LN 的存在推断尺度差异已消失。
- `implementation.json` 记录本机版本对应的 Detect、Validator、Predictor 和 NMS 相关实现，版本和参数见 `settings.json`。Ultralytics 8.4.101 的 fused Detect 去除 one-to-many，使用 one-to-one 的位置回归经 DFL、anchor 解码与 stride 缩放得到 xyxy，类别 logits 经 sigmoid。实际分支和各层形状见 `branches.csv`。Validator 设置 head.max_det，Predictor 在该版本设置为 max(300, max_det)，本实验走 Validator。
- 每张图在同一份 one-to-one 解码输出上重放 300/500/1000/2000/5000。按最大类别分数取 K 个位置，再对 K×3 的位置和类别组合取 K，K 为上限与位置数的较小值。两级索引均与安装版本核对。外部 Validator 同步上限，严格过滤分数后取前 K，端到端路径无额外 NMS。300 逐图比对原生结果。raw 绕过两级排序截断及外部限额，保留所有过 floor 的位置和类别组合，逐图处理密集张量。raw 用于诊断，不能视作部署性能。
- `images.csv` 记录各阶段数量、形状、丢弃量、最低分、各类占比及裂缝背景数。`summary.csv` 的触顶比例按最终过 floor 后数量计算。`gt.csv` 的排名是完整解码池中严格高于最佳同类候选的数量加一，平分时实际去留以原生索引为准。每个位置有三个分数，所以 raw 最大同类 IoU 与最大 IoU 相同，另列只取每个位置最高分类的 `max_argmax_same_iou`。前置背景数量和各类别竞争计数包括 floor 以下分数。背景仅指与所有 GT 最大 IoU < 0.1。
- 逐 GT 先判一对一 TP，再判无 IoU ≥ 0.5 定位、同类不过阈值但异类过阈值、所有类别低分、位置截断、组合截断、匹配冲突。按所有正确候选判断阶段，同时记录最佳框的各级去留。外部上限与内部同步，因此不会再次丢弃过阈值框。Coverage 允许一个框覆盖多个 GT。小裂缝按 960 下 GT 面积平方根 < 32 选取，核查完整 val 和仅 H8_50 的实际 GT 数，不硬编码 52 和 34。案例图绿色为 GT，橙色为最佳同类定位候选。
- `sweep.csv`、`sizes.csv`、`coverage.csv`、`fppi.csv`、`topk.csv` 和 `crack_confidence.csv` 分别给出各子集统计。Top-K 的每类预算最多为全局的三倍，比较时使用实际 proposals_per_image。mAP 使用过 floor 的全部保留框。`joint/effects.csv` 给出两种 BN 下从 300 到 1000 的增量及其差值，raw 另列。预测缓存按权重、数据、版本、校准、干预、内外上限和推理参数隔离，仅保存逐图稀疏结果和统计。

只打包最新一次完整运行的诊断表、配置和案例图，排除缓存、原生运行目录、权重及数据集。若最后一次为快速检查，请把 RUN 改为完整运行目录名。

```bash
BASE=outputs/yolo/analysis/dual_source_diagnostics
RUN=$(ls -1d "$BASE"/20*/ | sort | tail -1 | xargs basename)
tar -czf "dual_diagnostics_${RUN}.tar.gz" -C "$BASE/$RUN" \
  settings.json implementation.json bn candidate_cap joint
```


## Dual-Source Separate BN

Only the P3 Key BN is duplicated (128 additional trainable parameters at scale n).
P2 retains the original Key BN; convolution, activation, LayerNorm, Value projection,
sampling offsets, router and residual wiring are unchanged. Historical YAMLs and
checkpoints retain shared BN. Train from the same official YOLO26n weights and
mapping as Dual-Source, not from its trained checkpoint.

```bash
python -m pytest tests/unit/test_yolo_separate_bn.py tests/unit/test_yolo_dual_source.py -q --noconftest
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/r2_dual_source_separate_bn.yaml
python yolo_detector/scripts/eval_resolution.py --models r2 r2_p2_self_sampling r2_dual_source_sampling r2_dual_source_separate_bn --imgsz 960 --batch 1 --device cuda:0 --threshold 0.001 --threshold 0.003 --threshold 0.005
```

The shared-BN intervention script remains intended for the original shared-BN
checkpoint, not the separate-BN model.

## Frozen classification feature probes

在仓库根目录使用 Ultralytics 8.4.101、scikit-learn ≥ 1.3。脚本默认依次读取 `outputs/yolo/runs/{p2_mapped,p2_mapped_1536}/weights/best.pt`，两个 checkpoint 各运行 960、1536 两档。仅拟合独立的 CPU 线性探针，不训练 YOLO。使用训练导出的未融合 checkpoint，推理导出模型可能已经移除 one-to-many 分支。

完整 2×2 诊断使用原始 train 固定抽样 64 张和完整 val。

```bash
python -u yolo_detector/scripts/diagnose_cls_features.py \
  --device cuda:0 --imgsz 960 1536 --seed 0 --train-limit 64 --val-limit 0 \
  --train-data data/derived/yolo/original/data.yaml \
  --data data/derived/yolo/augmented/data.yaml
```

快速检查只使用一个 checkpoint。小样本可能缺类，留空的指标不能解释为零分。可重复传入 `--checkpoint LABEL PATH` 指定多个文件。

```bash
python -u yolo_detector/scripts/diagnose_cls_features.py \
  --checkpoint p2_mapped outputs/yolo/runs/p2_mapped/weights/best.pt \
  --device cuda:0 --imgsz 960 --train-limit 4 --val-limit 2 --seed 0
python -m pytest -q tests/unit/test_yolo_cls_features.py
```

输出在 `outputs/yolo/analysis/cls_features/probe-*/`。压缩最近一次运行的表格、说明和图像，排除原始特征、权重和数据集。

```bash
d=$(ls -td outputs/yolo/analysis/cls_features/probe-*/ | head -1) && tar -czf "${d%/}.tar.gz" -C "$d" sample_metadata.csv separability.csv linear_probe.csv distribution_shift.csv low_confidence_analysis.csv settings.json summary.md plots
```

### 样本和解释

- 复用 Assigner 诊断的方形 LetterBox、FP32 eval、batch=1、原生 E2E 双分支分配和 960 等效面积平方根分桶。保留全部分配正样本（包括零软目标），以及与裂缝 GT 的 IoU ≥ 0.5 且裂缝分数 < `--low`（默认 0.01）的所有点。多重命中取最大裂缝 IoU，原分配和低分标记独立。未分配的低分命中点仅作诊断，不能当作监督正样本或背景。
- 背景需未分配、网格中心位于有效图像且在所有 GT 框外、预测框与所有 GT 的最大 IoU < 0.1。按裂缝分数低于或达到 `--low` 分普通和高分背景，每图每分支每层每组固定种子无放回抽取至多 `--background` 个（默认 16）。这是几何近似，高分组代表相对较难的负样本。精确率和 PR-AUC 受抽样比例影响。
- `sample_metadata.csv` 的 file 和零基 row 对应压缩 NPZ 内同一行的 neck、cls 两个向量。anchor 是分支内展平索引，local 是该层行优先索引。正样本的 confidence 和 IoU 对应原分配 GT，未分配低分点对应裂缝 GT，背景记录裂缝分数和最大 IoU。三个类别的原始 sigmoid 分数另列。
- 每个 checkpoint、输入尺寸、分支、层及阶段单独拟合。StandardScaler 和 PCA 仅拟合训练正样本及抽样背景。Logistic Regression 仅拟合训练集对应两类，类别平衡，C=1，阈值 0.5。除全尺寸任务，还比较小裂缝与背景、小裂缝与小水渍。PR-AUC 用梯形积分。分类头原生裂缝分数的 AUC 在相同点上计算。训练指标仅作拟合内参考，验证分完整、仅 H8_50、排除 H8_50 三种。分支正样本可能不同，分支间比较要结合样本量。
- 先读 summary.md 和 linear_probe.csv。若探针在验证集明显优于原生分数，可进一步排查分类头及监督。若训练与验证表现相差明显，结合 distribution_shift.csv 的标准化中心漂移排查分布变化。若 Neck 与 cls 的表现不同，结合 separability.csv 检查同点的类内/类间距离、余弦和 Silhouette。距离矩阵每类最多抽 512 点，PCA 图每组最多 800 点。不同通道数的绝对距离不可直接比较。
- low_confidence_analysis.csv 对低分小裂缝逐点比较到训练裂缝和训练背景中心的距离，训练点排除自身。中心缺失时不作判断。结果是候选点级诊断，不能替代 GT 级检测评估或单独证明分配、监督的因果作用。

## P2 mapped Crack Positive-weighted BCE

`p2_mapped_crack_pos_w2` 用于验证提高裂缝分配前景点的分类监督能否改善低置信度漏检。对照组为 `p2_mapped`。使用 Ultralytics 8.4.101，两个实验的模型 YAML、数据、官方 `checkpoints/weights/yolo26n.pt` SHA256 和显式映射相同。输入 960、batch 16、100 epochs、workers 12、默认 seed 0，沿用原优化器和增强设置。

实验 YAML 的顶层 `crack_pos_weight` 默认为 1.0，本组为 2.0。两个分支分别读取自己的原生 Assigner 输出。在逐元素 BCE 后、原归一化前，仅当 foreground 为真且分配类别为 Crack 时，将该位置 Crack 通道的整个 BCE 乘 2。软标签的两个 BCE 项一起缩放，包括已分配但 Target Score 为零的点。背景、其他通道、目标分数、分母、Box/DFL、Loss Gain 与 E2E 调度均沿用原逻辑。该权重也会增强零目标分配点的向下梯度，不能由倍率推断置信度一定提高。

从仓库根目录开始新实验。默认输出 `outputs/yolo/runs/p2_mapped_crack_pos_w2`，已有目录时按 Ultralytics 规则递增。若目录递增，后续命令请使用实际运行目录。

```bash
python -u yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_crack_pos_w2.yaml
```

仅在同一实验中断后使用以下续训命令。保留原实验目录内的 `experiment.resolved.yaml`。项目训练入口会检查 last.pt 的倍率、epoch、优化器和实验身份，使用原生断点恢复后重新安装加权 Loss。直接调用第三方训练 CLI 无法恢复项目自定义 Loss。

```bash
python -u yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_crack_pos_w2.yaml --resume outputs/yolo/runs/p2_mapped_crack_pos_w2/weights/last.pt
```

统一评估使用完整 val、原生后处理、floor 0.001 和匹配 IoU 0.5。比较 `summary.csv` 的 mAP、Micro/Macro F2 和固定工作点 0.15，再对照 `sweep.csv` 的 small_crack_tp、crack_background_fp、各类 precision、recall、tp_count、fp_count 及 `budgets.csv` 的固定 FPPI Recall。分别查看 val、without_H8_50 和 only_H8_50。裂缝背景误检限定为与任意 GT 的最大 IoU < 0.1 的裂缝预测。类别混淆、重复检测等还需检查全部 crack_fp_count。

```bash
python -u yolo_detector/scripts/eval_resolution.py \
  --models p2_mapped p2_mapped_crack_pos_w2 --imgsz 960 --batch 1 --device cuda:0 \
  --threshold 0.001 --threshold 0.003 --threshold 0.005 \
  --output outputs/yolo/eval/crack_pos_w2
```

Assigner 复查沿用 64 张原始 train、seed 0 与完整 val。`summary.csv` 和 `gt.csv` 可按 branch、Crack、small 查看 Target Score、预测分数和正样本梯度。`classification.csv` 分解已分配类别、其他前景通道和未分配背景。native_logit_gradient_abs_sum 为同一批预测未加权时的值，logit_gradient_abs_sum 按 checkpoint 倍率计算。二者均为除以该分支原生分母、未乘分类增益和分支混合系数的直接 logit 梯度绝对值之和，属于冻结模型复算。不同 checkpoint 的预测及匹配可能变化，只有相同输入 logits 和分配结果的直接梯度才满足精确倍率。

```bash
python -u yolo_detector/scripts/diagnose_assigner.py \
  --checkpoint p2_mapped outputs/yolo/runs/p2_mapped/weights/best.pt \
  --checkpoint p2_mapped_crack_pos_w2 outputs/yolo/runs/p2_mapped_crack_pos_w2/weights/best.pt \
  --imgsz 960 --device cuda:0 --train-limit 64 --val-limit 0 --seed 0 \
  --output outputs/yolo/analysis/crack_pos_w2
```

打包最近一次统一评估和 Assigner 复查的结果，不含预测缓存、训练权重和数据集。

```bash
e=$(ls -td outputs/yolo/eval/crack_pos_w2/val-*/ | head -1) && a=$(ls -td outputs/yolo/analysis/crack_pos_w2/probe-*/ | head -1) && test -n "$e" && test -n "$a" && tar -czf "crack_pos_w2_$(date +%Y%m%d-%H%M%S).tar.gz" "$e" "$a"
```

单元测试与临时 checkpoint 保存恢复检查不执行训练循环。

```bash
python -m pytest -q tests/unit/test_yolo_crack_loss.py
```

## R2 × Crack Positive-weighted BCE

本次仅新增 `r2_crack_pos_w2`。仓库中的 `r2` 是评估别名，对应 `p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual`。新 YAML 与该实验只差 experiment、name 和顶层 crack_pos_weight=2.0。两者均为 2,617,851 个参数，按相同 SHA256 与映射从官方 `checkpoints/weights/yolo26n.pt` 迁移 588/964 个张量。四尺度 LFP、6 Snake + 2 Spiral、Branch-aware Router、P2 残差、两个 1.0 采样倍率、优化器及数据增强均保持一致。

|评估名称|特征结构|已分配裂缝前景的 Crack BCE 倍率|
|---|---|---:|
|p2_mapped|P2 mapped|1|
|r2|R2|1|
|p2_mapped_crack_pos_w2|P2 mapped|2|
|r2_crack_pos_w2|R2|2|

以下命令在仓库根目录、Ultralytics 8.4.101 环境执行。单元测试的官方映射及断点测试需要官方权重文件，可用 YOLO26N_TEST_WEIGHTS 指定位置。测试只初始化 Trainer 和模拟断点，不执行训练循环。

```bash
python -m pytest -q tests/unit/test_yolo_crack_loss.py
```

仅训练第四组，默认输出 `outputs/yolo/runs/r2_crack_pos_w2`。单卡、960、batch 16、100 epochs、seed 0、AMP 开启。已有目录时 Ultralytics 会递增目录名。下列四组对比命令使用各配置对应的标准目录。

```bash
python -u yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/r2_crack_pos_w2.yaml
```

如需恢复中断的同一实验，在上述训练命令后追加 `--resume outputs/yolo/runs/r2_crack_pos_w2/weights/last.pt`。保留同目录下的实验快照和权重映射记录。恢复后继续记录 Alpha 和 Router 统计。

统一评估使用同一完整 val、960、batch=1、原生后处理、max_det=300、conf floor=0.001、IoU=0.5。四组都使用各自 best.pt，核对网络连接、倍率和可用的训练及映射记录。

```bash
python -u yolo_detector/scripts/eval_resolution.py \
  --models p2_mapped r2 p2_mapped_crack_pos_w2 r2_crack_pos_w2 \
  --imgsz 960 --batch 1 --device cuda:0 \
  --threshold 0.001 --threshold 0.003 --threshold 0.005 \
  --output outputs/yolo/eval/r2_crack_pos_w2
```

- `summary.csv` 的工作点为 0.15，mAP 使用全部过 floor 的预测。`sweep.csv` 给出各阈值下 small_crack_tp、crack_fp_count、crack_background_fp 和各类 Precision、Recall、TP、FP。几何背景要求与所有 GT 的最大 IoU < 0.1。
- `budgets.csv` 按全类别 FPPI 上限选择最高 Micro Recall。`crack_budgets.csv` 独立限制全部裂缝 FP（10、20、50、100）或裂缝 FPPI（0.1、0.5、1、3、5、10），分母含无裂缝图像。逐个实际分数边界选择最多裂缝 TP，平局优先较少裂缝 FP、再取更高阈值。相同分数一起进入。小裂缝 Recall 沿用该阈值。查看实际花费，预算不一定用满。这些是验证集上的可达工作点，不能作为独立测试结果。
- 四组齐全时输出 `interactions.csv`，按相同分辨率、子集和阈值或预算对齐。交互量 = (R2_W2 − R2) − (P2_W2 − P2)。保留原始单位，比例差乘 100 得百分点。对 higher 指标，正值表示 W2 在 R2 上的增量更大。对 lower 指标，如裂缝 FP，负值表示 W2 在 R2 上引入的额外代价更小。结合各组绝对值比较，分别检查 val、without_H8_50 和 only_H8_50。单个 seed 无法证明统计显著性。

Assigner 复查用同一批原始 train 抽样和完整 val。保留原有显式 `--checkpoint LABEL PATH` 接口。四组模式下 `summary.csv` 同时报告包含和排除 H8_50 及该图单独的结果。`interactions.csv` 按分支、类别和尺寸汇总每个 GT 的正样本数量、Target Score、置信度和正样本直接 logit 梯度，标记为 descriptive。无正样本的 GT 不参与该 GT 的平均分数计算。结合 `classification.csv` 比较分配正样本与未分配背景的梯度，并区分加权值与同一预测的原生梯度。

```bash
python -u yolo_detector/scripts/diagnose_assigner.py \
  --models p2_mapped r2 p2_mapped_crack_pos_w2 r2_crack_pos_w2 \
  --imgsz 960 --device cuda:0 --train-limit 64 --val-limit 0 --seed 0 \
  --output outputs/yolo/analysis/r2_crack_pos_w2
```

以下一行打包两个输出目录中最近一次的结果，排除训练权重、数据集和预测缓存。

```bash
e=$(ls -td outputs/yolo/eval/r2_crack_pos_w2/val-*/ | head -1) && a=$(ls -td outputs/yolo/analysis/r2_crack_pos_w2/probe-*/ | head -1) && test -n "$e" && test -n "$a" && tar -czf "r2_crack_pos_w2_$(date +%Y%m%d-%H%M%S).tar.gz" "$e" "$a"
```

## 五组主消融与 LFP + Crack W2

仅新增训练 `p2_mapped_lfp_crack_pos_w2`。与 `p2_mapped_lfp` 共用四尺度 LFP、无 SFS，均为 2,516,900 个参数。两者从官方 `checkpoints/weights/yolo26n.pt` 校验同一 SHA256 并显式迁移 588/910 个张量。除实验名和输出名外，仅设置顶层 `crack_pos_weight: 2.0`。沿用 960、batch 16、100 epochs、seed 0 和 Ultralytics 8.4.101 默认开启的 AMP。O2O 和 O2M 都只加权分配给裂缝的前景点的裂缝类 BCE。保留原生分配、软标签、归一化和调度。

在仓库根目录运行。测试需提供官方权重。训练输出到 `outputs/yolo/runs/p2_mapped_lfp_crack_pos_w2`，其余实验直接读取已有 best.pt。恢复中断训练时仅给训练命令追加 `--resume outputs/yolo/runs/p2_mapped_lfp_crack_pos_w2/weights/last.pt`。

```bash
YOLO26N_TEST_WEIGHTS="$PWD/checkpoints/weights/yolo26n.pt" python -m pytest -q -rs tests/unit/test_yolo_crack_loss.py tests/unit/test_yolo_weight_mapping.py tests/unit/test_yolo_final_experiments.py tests/unit/test_yolo_resolution.py
python -u yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_crack_pos_w2.yaml
```

五组主消融与七组完整对照可任选其一。七组会同时生成五组主表和原四组 R2 × W2 交互效应表。

```bash
# 五组
python -u yolo_detector/scripts/eval_resolution.py --models baseline p2_mapped p2_mapped_crack_pos_w2 p2_mapped_lfp_crack_pos_w2 r2_crack_pos_w2 --imgsz 960 --batch 1 --device cuda:0 --threshold 0.001 --threshold 0.003 --threshold 0.005 --output outputs/yolo/eval/main_ablation

# 七组
python -u yolo_detector/scripts/eval_resolution.py --models baseline p2_mapped p2_mapped_crack_pos_w2 p2_mapped_lfp_crack_pos_w2 r2_crack_pos_w2 p2_mapped_lfp r2 --imgsz 960 --batch 1 --device cuda:0 --threshold 0.001 --threshold 0.003 --threshold 0.005 --output outputs/yolo/eval/main_ablation

# 七组 Assigner
python -u yolo_detector/scripts/diagnose_assigner.py --models baseline p2_mapped p2_mapped_crack_pos_w2 p2_mapped_lfp_crack_pos_w2 r2_crack_pos_w2 p2_mapped_lfp r2 --imgsz 960 --device cuda:0 --train-limit 64 --val-limit 0 --seed 0 --output outputs/yolo/analysis/main_ablation

# 打包上述目录中的评估及诊断报告，不含训练权重及外部预测缓存
tar -czf "main_ablation_$(date +%Y%m%d-%H%M%S).tar.gz" outputs/yolo/eval/main_ablation/val-*/ outputs/yolo/analysis/main_ablation/probe-*/
```

使用完整 val、原生后处理、max_det 300、置信度下限 0.001、匹配 IoU 0.5。保留完整扫描，固定比较 0.01、0.03、0.05、0.10、0.15，不逐模型挑选阈值。分别查看 val、without_H8_50、only_H8_50。

- `main_ablation.csv` 对每个分辨率、子集和阈值按上述五组顺序给出绝对值及 `delta_*`（当前减前一组，首行及未定义的差值留空）。比例差乘 100 得百分点。mAP 使用全部低阈值候选，预算指标沿用上节的 FPPI 规则，在同子集的各阈值行重复列出。实际花费及预算工作点见 `budgets.csv` 和 `crack_budgets.csv`。
- 主表还列出 Micro 和 Macro 的 Precision、Recall，各类 F1、F2，以及全类别 `tp_count`、`total_fp_count`、`fn_count`。Macro 沿用三个类别的算术平均。全部 FP 包括背景误检和错类预测。交互表对 FP、FN 标记 lower，对 TP、Precision、Recall、F1、F2、定位覆盖率与覆盖数量标记 higher。分母 `small_crack_gt` 只在主表检查一致性，组间差值应为 0。
- `small_crack_any_coverage_0.5` 为 `small_crack_covered_count` 除以 `small_crack_gt`。每个小裂缝 GT 只要与任意一个超过当前置信度阈值的预测框 IoU ≥ 0.5 就计一次，允许错类框和同一框覆盖多个 GT。`small_crack_recall` 仅使用同类一对一匹配的 TP。无小裂缝时两项比率及其差值留空。覆盖数量、分母和比率取自同一模型、分辨率、子集和阈值的评估结果。
- 同时检查小裂缝召回、全部裂缝 FP 和几何背景 FP。FP 增加表示成本增加。比较无 W2 和有 W2 时 P2 到 LFP、LFP 到 R2 的变化，结合 `interactions.csv` 判断组合效果。允许指标下降，单 seed 差值仅作描述。
- Assigner 的 `gt.csv`、`summary.csv` 和 `classification.csv` 分支统计正样本、Target Score、预测置信度和直接分类梯度。按实际 stride 标注，三尺度 baseline 的 P2 字段留空。原始训练集抽取 64 张，验证集全部使用。
