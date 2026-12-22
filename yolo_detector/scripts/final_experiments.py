"""Final YOLO ablations, held-out evaluation, profiling and seed replication."""
import argparse
import gzip
import json
import statistics
import tempfile
from pathlib import Path

import torch
import ultralytics

from yolo_detector.scripts import eval_conf_sweep as sweep
from yolo_detector.yolo.final_metrics import operating, report
from yolo_detector.yolo.router_ablation import MODES, intervention
from yolo_detector.yolo.trainer import YOLOTrainer
from yolo_detector.yolo.model_loader import HISTORICAL_RUN_NAMES, load_yolo
from yolo_detector.yolo.crack_ablation import COMPARISON_MODELS
from yolo_detector.yolo.yolo.sfs import BranchAwareSpatialRouter

FINAL = "p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual"
R2 = "p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual"
R2_W2 = "r2_crack_pos_w2"
FIXED_R2 = ("r2_snake100_spiral025", "r2_snake050_spiral025")
SELF_R2 = "r2_p2_self_sampling"
DUAL_R2 = "r2_dual_source_sampling"
SEPARATE_BN_R2 = "r2_dual_source_separate_bn"
R2_VARIANTS = (*FIXED_R2, SELF_R2, DUAL_R2, SEPARATE_BN_R2)
R2_FAMILY = (R2, R2_W2, *R2_VARIANTS)
MAIN = ("baseline", "p2_mapped", "p2_mapped_lfp", FINAL)
CONFIG = sweep.PROJECT_ROOT / "yolo_detector/configs/experiments"
BUDGETS = [("fp_per_image", v) for v in sweep.DEFAULT_FPPI] + [("total_fp", 20)]
NATIVE = dict(conf=.001, iou=.5, plots=False, verbose=False, save_json=False, save_txt=False)


def run_name(name, seed):
    return f"{name}_seed{seed}" if seed else name


def config(name, seed=0):
    if Path(name).name != name:
        raise ValueError("Use experiment YAML stems")
    cfg = sweep.load_yaml(CONFIG / f"{name}.yaml")
    if cfg["name"] != name:
        raise ValueError(f"Run name mismatch for {name}")
    if seed:
        cfg.update(name=run_name(name, seed), exist_ok=False)
        cfg["train"]["seed"] = seed
    return cfg


def train_seeds(args):
    for name in args.models:
        for seed in args.seeds:
            cfg = config(name, seed)
            path = sweep.resolve_path(Path(cfg["project"])) / cfg["name"]
            if not seed or path.exists():
                print("Reuse / skip", path, "check best.pt before summarizing")
                continue
            print("Train" if args.execute else "Plan", path)
            if args.execute:
                trainer = YOLOTrainer(CONFIG / f"{name}.yaml")
                trainer.config = cfg
                trainer.train()


def checkpoint(args, name, seed):
    cfg = config(name, seed)
    path = sweep.resolve_run_checkpoint(args.runs / cfg["name"] / "weights/best.pt")
    if not path.is_file():
        raise FileNotFoundError(path)
    return inspect_checkpoint(path, name, seed, cfg, load_yolo(path))


def inspect_checkpoint(path, name, seed, cfg, wrapper):
    """Validate the actual checkpoint even when supplied directly to diagnostics."""
    model = wrapper.model
    is_cell = name == R2 or name in COMPARISON_MODELS
    identities = {cfg["name"], HISTORICAL_RUN_NAMES.get(cfg["name"], cfg["name"])}
    train_args = (wrapper.ckpt or {}).get("train_args") or {}
    if is_cell:
        if (train_args.get("imgsz", 960) != cfg["train"]["imgsz"] or train_args.get("seed", seed) != seed):
            raise ValueError(f"Training resolution or seed mismatch in {path}")
        if train_args.get("name") and train_args["name"] not in identities:
            raise ValueError(f"Training run name mismatch in {path}")
    run = path.parent.parent
    snapshot = run / "experiment.resolved.yaml"
    actual = sweep.load_yaml(snapshot) if snapshot.exists() else {}
    if actual:
        # The training serializer stringifies integer layer and branch keys.
        expected = json.loads(json.dumps(cfg.get("weight_mapping")))
        saved = json.loads(json.dumps(actual.get("weight_mapping")))
        if actual["train"].get("seed", 0) != seed or saved != expected:
            raise ValueError(f"Seed or mapping mismatch in {snapshot}")
        if is_cell:
            if (actual.get("experiment", name) not in identities | {cfg["experiment"], name}
                    or actual["train"].get("imgsz", 960) != cfg["train"]["imgsz"]
                    or actual.get("crack_pos_weight", 1.) != cfg.get("crack_pos_weight", 1.)):
                raise ValueError(f"Experiment or Crack loss mismatch in {snapshot}")
    if float(getattr(model, "crack_pos_weight", 1.0)) != float(cfg.get("crack_pos_weight", 1.0)):
        raise ValueError(f"Crack loss configuration mismatch in {path}")
    architecture = model.yaml
    if cfg["model"].endswith(".yaml"):
        expected_yaml = sweep.load_yaml(sweep.resolve_path(Path(cfg["model"])))
        layers = expected_yaml["backbone"] + expected_yaml["head"]
        if len(layers) != len(model.model):
            raise ValueError(f"Layer count mismatch in {path}")
        for layer, (inputs, _, kind, _) in zip(model.model, layers):
            if layer.f != inputs or type(layer).__name__ != kind.split(".")[-1]:
                raise ValueError(f"Layer {layer.i} does not match {cfg['model']}")
        if "dynamic_mixed" in name or name in R2_FAMILY:
            sampling = model.model[23].snake_sfs
            if sampling.snake_heads != (6 if name in (FINAL, *R2_FAMILY) else 4):
                raise ValueError(f"Unexpected Router head allocation in {path}")
            if isinstance(sampling.router, BranchAwareSpatialRouter) != (name in R2_FAMILY):
                raise ValueError(f"Unexpected Router type in {path}")
            if name in (R2, R2_W2) and (
                sampling.n_heads != 8 or sampling.n_points != 5
                or tuple(sampling.directions) != (0, 30, 60, 90, 120, 150)
                or sampling.spacing != 1 or sampling.max_step_offset != 1
            ):
                raise ValueError(f"Unexpected R2 sampling geometry in {path}")
            expected_scales = tuple(layers[23][3][-2:]) if name in R2_VARIANTS else (1., 1.)
            if (sampling.snake_scale, sampling.spiral_scale) != expected_scales:
                raise ValueError(f"Sampling scales in {path} do not match {cfg['model']}")
    elif len(model.model) != 24 or model.stride.tolist() != [8, 16, 32]:
        raise ValueError(f"Expected YOLO26 baseline in {path}")
    mapping = run / "weight_mapping.json"
    recorded = json.loads(mapping.read_text()) if mapping.exists() else {}
    source = (recorded.get("pretrained_weights") or {}).get("sha256")
    if source and source != cfg.get("weight_mapping", {}).get("source_sha256"):
        raise ValueError(f"Unexpected pretrained source in {mapping}")
    if recorded and cfg.get("weight_mapping"):
        count = recorded["summary"]["transferred_tensors"]
        expected = 586 if name == "p2_mapped_snake_sfs" else 588
        if (name.startswith("p2_mapped") or name in R2_FAMILY) and count != expected:
            raise ValueError(f"Unexpected transfer count {count} in {mapping}")
    if not actual:
        print("No resolved training snapshot, using repository config", path)
    return dict(path=str(path), sha256=sweep.sha256(path), architecture=architecture, config=cfg, resolved=actual,
                source_sha256=source, mapping_summary=recorded.get("summary"))


def collect(args, info, split, directory, mode=None, mean=None):
    paths, names = sweep._dataset_split(args.data, split)
    if not paths or names != dict(enumerate(sweep.CLASS_NAMES)):
        raise ValueError(f"Bad dataset split {split}")
    native = dict(NATIVE, imgsz=args.imgsz, batch=args.batch, device=args.device)
    settings = dict(schema=1, checkpoint=info["sha256"], split=split, mode=mode,
                    mean=mean, shuffle_seed=args.shuffle_seed, native=native,
                    dataset=sweep.dataset_fingerprint(paths), data_sha256=sweep.sha256(args.data),
                    predict=sweep.load_yaml(sweep.PREDICT_CONFIG), ultralytics=ultralytics.__version__)
    cache = args.output / "cache" / (sweep.fingerprint(settings) + ".json.gz")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        with gzip.open(cache, "rt") as stream:
            stats, records = json.load(stream)
    else:
        evaluator = sweep.YOLOEvaluator(sweep.PREDICT_CONFIG, model_path=info["path"])
        with intervention(evaluator.model, mode, mean, args.shuffle_seed) as observed:
            records = evaluator.collect_validation_detections(
                args.data, split, sweep.CLASS_NAMES, project=str(directory), name=split,
                exist_ok=False, **native)
        stats = observed.result()
        if mode == "dynamic" and not observed.count:
            raise RuntimeError("No Router output observed")
        sweep.validate_cached_split(records, paths)
        sweep.write_cache(cache, [stats, records])
    sweep.validate_cached_split(records, paths)
    sweep.write_json(directory / f"{split}.json", dict(settings=settings, cache=str(cache), router=stats))
    return [sweep.ImageDetections.from_record(r, .5) for r in records], stats


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["model"], row["group"]), []).append(row)
    for (model, group), samples in groups.items():
        for metric, value in samples[0].items():
            if metric in ("model", "group", "seed", "conf"):
                continue
            values = [r[metric] for r in samples if r[metric] is not None]
            if values:
                yield dict(model=model, group=group, metric=metric, n=len(values),
                           mean=statistics.mean(values), std=statistics.stdev(values) if len(values)>1 else None)


def evaluate(args, jobs, out):
    tables = dict(metrics=[], sizes=[], budgets=[], confusion=[])
    if args.split == "test":
        val_paths = {p.resolve() for p in sweep._dataset_split(args.data, "val")[0]}
        if any(p.resolve() in val_paths for p in sweep._dataset_split(args.data, "test")[0]):
            raise ValueError("Validation and test splits share image paths")
    mean = None
    for i, (name, seed, mode, info) in enumerate(jobs):
        directory = out / f"model_{i}"
        directory.mkdir()
        tag = dict(model=mode or name, seed=seed)
        print(tag, flush=True)
        val, stats = collect(args, info, "val", directory, mode, mean if mode == "fixed_mean" else None)
        if mode == "dynamic":
            mean = [stats["snake_mean"], stats["spiral_mean"]]
        images = val if args.split == "val" else collect(args, info, "test", directory, mode, mean)[0]
        if mode:
            for threshold in sweep.CONFIDENCE_THRESHOLDS:
                sweep_rows, _, _ = operating(images, threshold)
                tables.setdefault("sweep", []).extend(dict(**tag, conf=threshold, **r) for r in sweep_rows)
        rows, matrix, sizes = report(images, directory)
        tables["metrics"].extend(dict(**tag, conf=.15, **r) for r in rows)
        tables["sizes"].extend(dict(**tag, conf=.15, **r) for r in sizes)
        for label, counts in zip((*sweep.CLASS_NAMES, "Background"), matrix):
            tables["confusion"].append(dict(**tag, predicted=label, **dict(zip((*sweep.CLASS_NAMES, "Background"), counts))))
        for point in sweep.recall_at_budgets(val, .001, BUDGETS):
            results, _, _ = operating(images, point["conf"])
            for row in results[:4]:
                tables["budgets"].append(dict(**tag, unit=point["budget_type"], budget=point["budget"],
                    val_conf=point["conf"], val_fp=point["total_fp_count"], actual_fp=results[3]["fp"],
                    actual_fppi=results[3]["fppi"], group=row["group"], recall=row["recall"]))
    if args.task == "summary":
        tables["aggregate"] = list(summarize(tables["metrics"]))
        for table, keys in (("sizes", ("class", "size")), ("budgets", ("unit", "budget", "group"))):
            grouped = [dict(model=r["model"], group="/".join(str(r[k]) for k in keys),
                            **{k:v for k,v in r.items() if k not in (*keys, "model")}) for r in tables[table]]
            tables[table + "_aggregate"] = list(summarize(grouped))
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["router", "val", "test", "benchmark", "seeds", "summary"])
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--runs", type=Path, default=sweep.DEFAULT_MODELS_ROOT)
    parser.add_argument("--data", type=Path, default=sweep.AUGMENTED_DATA_YAML)
    parser.add_argument("--output", type=Path, default=Path("outputs/yolo/eval/final"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--execute", action="store_true", help="Launch missing nonzero seeds using experiment YAMLs")
    args = parser.parse_args(argv)
    if args.batch is None:
        args.batch = 1 if args.task == "benchmark" else 16
    if min(args.seeds + [args.warmup]) < 0 or min(args.batch, args.iterations, args.imgsz) < 1 or args.imgsz % 32:
        parser.error("Invalid batch, iterations, warmup, seed or image size")
    args.split = "val" if args.task in ("router", "benchmark", "val") else "test"
    if args.task == "router":
        args.models = args.models or [FINAL]
        if len(args.models) != 1 or args.models[0] not in (FINAL, *R2_FAMILY):
            parser.error("Choose one 6S2P experiment for router ablation")
    else:
        args.models = args.models or (MAIN[1:] if args.task in ("seeds", "summary") else MAIN)
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate models or seeds")
    for key in ("data", "runs", "output"):
        setattr(args, key, sweep.resolve_path(getattr(args, key)))
    if args.task == "seeds":
        return train_seeds(args)
    jobs = []
    for name in args.models:
        for seed in (args.seeds if args.task == "summary" else [0]):
            info = checkpoint(args, name, seed)
            for mode in (MODES if args.task == "router" else (None,)):
                jobs.append((name, seed, mode, info))
    args.output.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=args.task+"-", dir=args.output))
    settings = dict(args=vars(args), jobs=jobs, torch=torch.__version__, ultralytics=ultralytics.__version__,
                    conf=.15, match_iou=.5, native=NATIVE, calibration="val", budgets=BUDGETS,
                    gt_size_edges=[32,96], labels=sweep.CLASS_NAMES)
    sweep.write_json(out / "settings.json", json.loads(json.dumps(settings, default=str)))
    if args.task == "benchmark":
        from yolo_detector.yolo.benchmark import measure
        tables = dict(benchmark=[measure(args, name, info["path"]) for name, _, _, info in jobs])
    else:
        tables = evaluate(args, jobs, out)
    for name, rows in tables.items():
        sweep.write_csv(rows, out / f"{name}.csv", tuple(rows[0]))
    sweep.write_json(out / "results.json", tables)
    print(out)


if __name__ == "__main__":
    main()
