"""Dual-Source L23 BN diagnostics on native validation predictions."""
import argparse
import csv
import inspect
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.dataset_config import ORIGINAL_DATASET_DIR
from yolo_detector.scripts import eval_resolution as res
from yolo_detector.scripts.final_experiments import DUAL_R2, SELF_R2
from yolo_detector.yolo import dual_bn, dual_report as report, candidate_trace as trace

sweep = res.sweep
OUTPUT = Path("outputs/yolo/analysis/dual_source_diagnostics")
CAPS = (300, 500, 1000, 2000, 5000, "raw")


def audit():
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.engine.predictor import BasePredictor
    from ultralytics.nn.modules.head import Detect
    from ultralytics.utils.nms import non_max_suppression

    sources = {fn.__qualname__: inspect.getsource(fn) for fn in (
        Detect.forward, Detect._inference, Detect._get_decode_boxes, Detect.postprocess, Detect.get_topk_index,
        trace.DetectionValidator.postprocess, non_max_suppression)}
    for fn in (BasePredictor.setup_model, BaseValidator.__call__):
        sources[fn.__qualname__] = [line.strip() for line in inspect.getsource(fn).splitlines() if "max_det" in line]
    return sources


def cache_settings(base, mode, calibration, caps):
    return dict(base, bn=mode, calibration_sha256=sweep.fingerprint(calibration or {}),
                replay=[dict(max_det=k, anchor_topk=k, pair_topk=k, validator_max_det=k)
                        if k != "raw" else dict(raw=True, topk=None, max_det=None) for k in caps])


def append(out, tables):
    for name, rows in tables.items():
        if not rows:
            continue
        path = out / f"{name}.csv"
        fields = tuple(dict.fromkeys(k for row in rows for k in row))
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fields)
            if not exists:
                writer.writeheader()
            writer.writerows(rows)


def save(out, rows, **extra):
    sweep.write_json(out / "summary.json", dict(summary=rows, **extra))
    lines = ["# " + out.name, "", "mAP 使用 floor 以上全部框。下表按 conf > 0.001、IoU ≥ 0.5 统计。",
             "背景指最大 IoU < 0.1。排名在截断前计算，raw 是无 Top-K 的自定义诊断。", "",
             "|模型|BN|上限|子集|mAP50|mAP50-95|裂缝背景 FP|小裂缝 TP/GT|定位失败|两级截断|排名中位数|",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("|{model}|{bn}|{cap}|{subset}|{map50:.4f}|{map50_95:.4f}|{crack_background}|"
                     "{small_tp}/{small_gt}|{small_localization}|{lost}|{rank_median}|".format(
                         **r, lost=r["small_anchor_topk"] + r["small_pair_topk"]))
    if "features" in extra:
        lines += ["", "绝对标准化均值差按通道平均，依次为 BN 输入、BN 输出、LayerNorm 和 Value。"]
        for f in extra["features"]:
            lines.append("- {bn} {region}  {input_mean_abs_gap:.4f} → {bn_mean_abs_gap:.4f} → "
                         "{ln_mean_abs_gap:.4f} → {value_mean_abs_gap:.4f}，残差比 {residual_ratio:.5f}".format(**f))
    if "effects" in extra:
        lines += ["", "交互量为 C 扩容增量减 A 扩容增量。排名与前置背景数来自未截断预测，仅受 BN 影响。"]
        for e in extra["effects"]:
            if e["subset"] == "val":
                lines.append("- {metric}  BN@300 {bn_at_300:+.5g}，扩容@A {cap_at_A:+.5g}，交互 {interaction:+.5g}".format(**e))
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(out, rows, features):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    if features:
        for r in features:
            ax.plot(["Input", "BN", "LN", "Value"], [r[k + "_mean_abs_gap"] for k in ("input", "bn", "ln", "value")],
                    marker="o", label=r["bn"]+" "+r["region"])
        ax.set_ylabel("Mean absolute standardized P2/P3 gap")
    else:
        for model, bn in sorted({(r["model"], r["bn"]) for r in rows}):
            data = [r for r in rows if r["model"] == model and r["bn"] == bn and r["subset"] == "val"]
            ax.plot([str(r["cap"]) for r in data], [r["small_tp"] for r in data], marker="o", label=model+" "+bn)
        ax.set(xlabel="Candidate cap", ylabel="Small crack TP at floor")
    ax.legend()
    fig.savefig(out / "comparison.png")
    plt.close(fig)


def joint(out, rows):
    effects = []
    for subset in sorted({r["subset"] for r in rows}):
        cells = {(r["bn"], r["cap"]): r for r in rows if r["subset"] == subset}
        for metric in ("map50", "map50_95", "small_recall", "small_tp", "crack_background", "rank_median",
                       "background_ahead_mean", "tp", "fp", "small_anchor_topk", "small_pair_topk"):
            a, b, c, d = (cells[k][metric] for k in (("A", 300), ("A", 1000), ("C", 300), ("C", 1000)))
            if None not in (a, b, c, d):
                effects.append(dict(subset=subset, metric=metric, bn_at_300=c-a, bn_at_1000=d-b,
                                    cap_at_A=b-a, cap_at_C=d-c, interaction=(d-c)-(b-a)))
    append(out, dict(effects=effects, summary=rows))
    save(out, rows, effects=effects)
    plot(out, rows, None)


def parse(argv, full):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    parser.add_argument("--calibration-data", type=Path, default=ORIGINAL_DATASET_DIR / "data.yaml")
    parser.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibration-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    if full:
        parser.add_argument("--models", nargs="+", choices=["r2", SELF_R2, DUAL_R2], default=["r2", SELF_R2, DUAL_R2])
    args = parser.parse_args(argv)
    if not full:
        args.models = [DUAL_R2]
    if any(n is not None and n < 1 for n in (args.calibration_limit, args.val_limit)):
        parser.error("Limits must be positive")
    return args


def run(argv=None, *, full=False):
    args = parse(argv, full)
    models = {name: res.checkpoint(args, res.MODELS[name], 0) for name in args.models}
    paths, names = sweep._dataset_split(args.data, "val")
    if sum(p.name.casefold() == res.SPECIAL.casefold() for p in paths) != 1:
        raise ValueError("Expected exactly one H8_50.jpg in validation")
    if not paths or names != dict(enumerate(sweep.CLASS_NAMES)):
        raise ValueError("Expected three-class validation set")
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=args.output))
    val = args.data
    if args.val_limit:
        paths = sorted(paths, key=lambda p: (p.name.casefold() != res.SPECIAL.casefold(), str(p)))[:args.val_limit]
        manifest = out.resolve() / "val.txt"
        manifest.write_text("".join(str(p.absolute()) + "\n" for p in paths))
        val = out.resolve() / "subset.yaml"
        val.write_text(yaml.safe_dump(dict(path=str(out.resolve()), train="unused", val=str(manifest), names=names)))
    sources = audit()
    sweep.write_json(out / "implementation.json", sources)
    native = dict(res.NATIVE, imgsz=960, batch=1, workers=0, device=args.device, max_det=300, half=False)
    base = dict(res.cache_settings(args.data, paths), schema_diagnostics=2, torch=str(torch.__version__),
                implementation=sweep.fingerprint(sources), native_args=native)
    settings = dict(base, val_count=len(paths), thresholds=report.THRESHOLDS, topk=report.KS,
                    fppi=report.cf.BUDGETS, coverage_iou=report.IOUS, match_iou=.5, runs=[])
    bn, caps, factorial = (out / name for name in ("bn", "candidate_cap", "joint"))
    calibration = None
    if DUAL_R2 in models:
        bn.mkdir()
        train = dual_bn.train_images(args.calibration_data, args.data, args.calibration_limit, args.seed)
        calibration = dual_bn.calibrate(Path(models[DUAL_R2]["path"]), train, args.device)
        calibration.update(data=str(args.calibration_data), seed=args.seed, count=len(train),
                           train_sha256=sweep.dataset_fingerprint(train), images=list(map(str, train)),
                           preprocessing="OpenCV BGR to RGB, square LetterBox 960, /255, batch=1, eval, no augmentation",
                           B="Start checkpoint. EMA P2 then P3 per image, unbiased variance, cumulative if momentum=None.",
                           C="FP64 Chan merge per source including padding, variance M2/(N-1).",
                           D="Per-call batch statistics, no running buffers")
        sweep.write_json(bn / "calibration.json", calibration)
    if full:
        caps.mkdir()
    cache = args.output / "prediction_cache"
    summaries, features, joint_rows = defaultdict(list), [], []
    for name, info in models.items():
        dual = name == DUAL_R2
        for mode in ("ABCD" if dual else ["original"]):
            limits = (300,)
            if full:
                if mode in ("A", "original"):
                    limits = CAPS
                elif mode == "C":
                    limits = (300, 1000, "raw")
            key = cache_settings(dict(base, model=name, checkpoint_sha256=info["sha256"]),
                                 mode, calibration if dual else None, limits)
            folder = cache / sweep.fingerprint(key)
            folder.mkdir(parents=True, exist_ok=True)
            observer = trace.Observer(limits, folder, mode if dual else None, calibration)
            records, file, reused = sweep.load_predictions(Path(info["path"]), val, paths, folder, key, native,
                out / "native" / f"{name}_{mode}", observer=observer)
            settings["runs"].append(dict(**key, checkpoint=info["path"], reused=reused, cache=str(file)))
            sweep.write_json(out / "settings.json", settings)
            if dual:
                stats = defaultdict(list)
                report.aggregate(records, calibration, mode, stats)
                append(bn, stats)
                features.extend(stats["features"])
            for cap in limits:
                targets = []
                if dual and cap == 300:
                    targets.append(bn)
                if full and (mode in ("original", "A", "C")):
                    targets.append(caps)
                print(name, mode, cap, "cached" if reused else "replayed", flush=True)
                data = [trace.materialize(r, folder, cap) for r in records]
                tables = defaultdict(list)
                tag = dict(model=name, bn=mode, cap=cap)
                report.analyze(data, tag, tables, targets[0])
                for target in targets:
                    append(target, tables)
                    summaries[target].extend(tables["summary"])
                if dual and mode in ("A", "C") and cap in (300, 1000, "raw"):
                    joint_rows.extend(tables["summary"])
                del data, tables
            append(bn if dual else caps, dict(branches=[dict(model=name, bn=mode, image=r["image"], **r["branches"])
                                                        for r in records]))
            del records
    for directory, rows in summaries.items():
        save(directory, rows, **(dict(features=features) if directory == bn else {}))
        plot(directory, rows, features if directory == bn else None)
    if full and joint_rows:
        factorial.mkdir()
        joint(factorial, joint_rows)
    print(out)
    return out


if __name__ == "__main__":
    run()
