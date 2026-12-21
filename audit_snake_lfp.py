#!/usr/bin/env python3
"""从 tunnel_inspection 根目录运行。只读检查数据、训练记录和 val 预测缓存。
依赖 Pillow、PyYAML。无需 GPU，不加载 .pt 对象，不修改数据，不训练模型。
可用 python audit_snake_lfp.py --root /path/to/tunnel_inspection
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
RUNS = {
    "r2_dual_source_sampling": (588, 34),
    "r2_p2_self_sampling": (588, 34),
    "r2_snake100_spiral025": (588, 34),
    "r2_snake050_spiral025": (588, 34),
    "p2_mapped": (588, 29),
    "p2_lfp": (588, 33),
    "p2_mapped_lfp": (588, 33),
    "p2_lfp_3scale": (588, 32),
    "p2_mapped_lfp_3scale": (588, 32),
    "p2_mapped_snake_sfs": (586, 26),
    "p2_mapped_snake_sfs_p2_only": (588, 28),
    "p2_mapped_snake_sfs_p2_only_residual": (588, 30),
    "p2_mapped_lfp_snake_sfs_p2_only_residual": (588, 34),
    "p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual": (588, 34),
    "p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual": (588, 34),
    "p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual": (588, 34),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as fh:
        return (json.load(fh) if path.suffix == ".json" else yaml.safe_load(fh)) or {}


def images(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    return {p.name: p for p in folder.iterdir() if p.suffix.lower() in EXT}


def data_audit(root):
    base = root / "data/derived/yolo"
    org, aug = base / "original", base / "augmented"
    orig = images(org / "images/train")
    added = images(aug / "images/train").keys() - orig.keys()
    indices = Counter()
    suspicious = []
    for name in sorted(added):
        found = re.fullmatch(r"aug_(?:crack|spalling)_(\d+)\.jpg", name)
        if found:
            indices[int(found[1])] += 1
        else:
            suspicious.append(name)
    dup = [idx for idx, n in indices.items() if n > 1]
    print(f"原训练图 {len(orig)}，增强新增 {len(added)}，重复裁剪序号 {len(dup)}，非默认命名 {len(suspicious)}")
    print("重复序号示例", dup[:6], "非默认命名示例", suspicious[:4])
    tr = {Path(n).stem for n in orig}
    for split in ("val", "test"):
        val = {Path(n).stem for n in images(org / "images" / split)}
        print(split, "与原训练集同名", len(val & tr), "与训练新增样本同名", len(val & {Path(n).stem for n in added}))
    counts, kept, near, narrow, missing, invalid = Counter(), Counter(), [], [], [], 0
    for name, path in sorted(orig.items()):
        label = org / "labels/train" / (path.stem + ".txt")
        if not label.is_file():
            missing.append(name)
            continue
        with Image.open(path) as im:
            w, h = im.size
        for j, line in enumerate(label.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                cl, cx, cy, bw, bh = map(float, line.split())
                if cl not in (0, 1, 2) or not all(math.isfinite(x) for x in (cx, cy, bw, bh)):
                    raise ValueError
            except ValueError:
                invalid += 1
                continue
            cl = int(cl)
            counts[cl] += 1
            # Match instance_crop.read_boxes + clip_box including its ordering of floating operations.
            width = min(w, max(0, (cx + bw / 2) * w)) - min(w, max(0, (cx - bw / 2) * w))
            height = min(h, max(0, (cy + bh / 2) * h)) - min(h, max(0, (cy - bh / 2) * h))
            side = min(width, height)
            if side >= 1:
                kept[cl] += 1
            elif cl == 0:
                entry = (name, j, round(side, 10))
                # 8 decimal YOLO encoding permits a rounding error of about 0.5e-8 * image size.
                (near if 1 - side <= 5.1e-9 * max(h, w) + 1e-10 else narrow).append(entry)
    print("类别 0/1/2 分别为裂缝、剥落、水渍。原始框", dict(counts), "增强候选阶段通过尺寸过滤", dict(kept))
    print(f"裂缝候选中接近 1px 且被跳过 {len(near)}，更窄 {len(narrow)}，缺标签 {len(missing)}，格式异常行 {invalid}")
    print("示例 (图名, 标签行号, 短边像素)", (near + narrow)[:8])
    limit = max(0, 900 - kept[0]) + max(0, 700 - kept[1])
    print(f"默认目标 900/700、离线 mosaic=0 时，成功裁剪数上限估计 {limit}。自定义目标请另行核对。")
    if len(added) > limit or dup or suspicious:
        print("需排查旧文件或自定义增强设置。请核对生成日志，不要据此直接删除文件。")
    else:
        print("未发现明显数量或命名异常。仅凭现有目录仍不能排除旧文件。")


def run_audit(runs):
    found = {}
    if not runs.is_dir():
        raise FileNotFoundError(runs)
    for path in sorted(runs.iterdir()):
        tag = next((t for t in RUNS if re.fullmatch(re.escape(t) + r"(?:\d+)?", path.name)), None)
        if not tag or not path.is_dir():
            continue
        meta = read(path / "metadata.json")
        report = read(path / "weight_mapping.json")
        args = read(path / "experiment.resolved.yaml")
        train = args.get("ultralytics_args") or read(path / "args.yaml") or args.get("train", {})
        summary = report.get("summary", {})
        expected, detect = RUNS[tag]
        print("\n", path.name, "commit", (meta.get("git_commit") or "缺失")[:12], "版本", meta.get("versions", {}).get("ultralytics"))
        print("训练参数", {k: train.get(k) for k in ("imgsz","batch","epochs","seed","deterministic","amp","optimizer")})
        actual = summary.get("transferred_tensors")
        print("映射张量", actual, "预期", expected, "请核实版本或报告" if expected != actual else "")
        print("源权重 SHA256", (report.get("pretrained_weights") or meta.get("pretrained_weights") or {}).get("sha256"))
        groups = report.get("mappings", [])
        expected_pairs = {(f"model.23.{family}.{k}", f"model.{detect}.{family}.{k+1}")
                          for family in ("cv2", "cv3", "one2one_cv2", "one2one_cv3") for k in range(3)}
        pairs = {(g.get("source"), g.get("target")) for g in groups}
        print("预期的 12 个 Detect 分支映射中，缺少", len(expected_pairs - pairs), "个，缺失报告时全部显示缺少")
        print("原 L13/L16 跳过项", [(x.get("source"),x.get("reason")) for g in groups for x in g.get("skipped", [])
              if x.get("source","").startswith(("model.13.", "model.16."))][:8])
        snap = read(path / "model.yaml")
        print("自定义层", [(i, x[2], x[0]) for i,x in enumerate(snap.get("backbone", [])+snap.get("head", []))
              if x[2] in ("LFP", "SnakeSFS", "ResidualSnakeSFS", "ResidualDynamicMixedSFS", "ResidualDualSourceSFS")])
        router_path = path / "router_stats.csv"
        if ("_dynamic_mixed_" in tag or tag.startswith("r2_")) and not router_path.is_file():
            print("缺少 router_stats.csv")
        elif router_path.is_file():
            with router_path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            invalid = []
            for row in rows:
                snake, spiral = float(row["snake_mean"]), float(row["spiral_mean"])
                if not (0 <= snake <= 1 and 0 <= spiral <= 1 and abs(snake + spiral - 1) <= 1e-5
                        and 0 <= float(row["entropy_nats"]) <= math.log(2) + 1e-5
                        and all(0 <= float(row[k]) <= 0.50001 for k in ("snake_std", "spiral_std"))):
                    invalid.append(row["epoch"])
            print("Router 记录数、异常轮次、最后一轮", len(rows), invalid, rows[-1] if rows else None)
        checkpoint = path / "weights/best.pt"
        if checkpoint.is_file():
            found[path.name] = sha(checkpoint)
            print("best.pt SHA256", found[path.name])
        else:
            print("缺少 best.pt")
        if (path / "residual_stats.csv").is_file():
            with (path / "residual_stats.csv").open() as f:
                a = [float(x["alpha"]) for x in csv.DictReader(f)]
            if a:
                print("alpha 记录数、首末值、全部有限、是否出现非零", len(a), a[0], a[-1], all(map(math.isfinite,a)), any(v != 0 for v in a))
    if not found:
        print("没有找到匹配的 best.pt。")
    return found


def cache_audit(sweeps, hashes):
    if not sweeps.is_dir():
        raise FileNotFoundError(sweeps)
    done = set()
    for path in sorted(sweeps.glob("*/settings.json")):
        info = read(path)
        cfg = info.get("cache_settings", {})
        if cfg.get("split") != "val" or cfg.get("native_args", {}).get("imgsz") != 960:
            continue
        floor = float(cfg["native_args"]["conf"])
        signatures = {}
        for name, digest in hashes.items():
            key = json.dumps({"model_sha256": digest, **cfg}, sort_keys=True, allow_nan=False).encode()
            signatures.setdefault(hashlib.sha256(key).hexdigest(), []).append(name)
        for r in info.get("prediction_caches", []):
            obj = Path(r["cache"])
            if obj.name in done or not r["model"].startswith("p2"):
                continue
            done.add(obj.name)
            loc = sweeps / "prediction_cache" / obj.name
            if not loc.is_file():
                loc = obj
            print("\n缓存",r["model"],"对应当前本地权重",signatures.get(obj.name.removesuffix(".json.gz"), "没有匹配，请核对历史权重"),"数据指纹",cfg.get("dataset_sha256","")[:12])
            if not loc.is_file():
                print("未找到",loc)
                continue
            with gzip.open(loc,"rt",encoding="utf8") as f:
                recs=json.load(f)
            print("图数",len(recs),"缓存中保留至少 300 个框的图数",sum(len(t["scores"])>=300 for t in recs))
            for thr in sorted({floor,0.01}):
                if thr < floor:
                    continue
                stats = [0]*4
                for t in recs:
                    for c,sz,ious in zip(t["gt_classes"],t["gt_sizes"],t["iou"],strict=True):
                        if c != 0 or sz >= 32:
                            continue
                        preds=[(iou,cl) for iou,cl,score in zip(ious,t["classes"],t["scores"],strict=True) if score > thr]
                        stats[0]+=1
                        stats[1]+=any(iou >= .3 for iou,_ in preds)
                        stats[2]+=any(iou >= .5 for iou,_ in preds)
                        stats[3]+=any(iou >= .5 and cl == 0 for iou,cl in preds)
                print(f"conf>{thr:g} 小裂缝 GT/任意类覆盖@0.3/任意类覆盖@0.5/同类覆盖@0.5", stats)
    if not done:
        print("没找到 960 val 的 P2 扫描记录。")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd(),help="项目根目录")
    root=ap.parse_args().root.resolve()
    print("只读检查。覆盖数允许一个预测覆盖多个 GT，不等于一对一 TP。")
    try:
        data_audit(root)
    except (OSError, ValueError, KeyError) as err:
        print("数据检查不完整",err)
    digests={}
    try:
        digests=run_audit(root/"outputs/yolo/runs")
    except (OSError, ValueError, KeyError, yaml.YAMLError) as err:
        print("训练记录检查不完整",err)
    try:
        cache_audit(root/"outputs/yolo/eval/sweep",digests)
    except (OSError, ValueError, KeyError, EOFError) as err:
        print("缓存检查不完整",err)


if __name__=="__main__":
    main()
