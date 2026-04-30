#!/usr/bin/env python3
"""
Frozen decoder ablation for tunnel-defect instance masks.

Supported variants:
  - origin
  - modified_task_prompt_off
  - modified_small_gate
  - modified_large_gate
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw


TASK_VOCAB = {
    "Crack": 0,
    "Spalling": 1,
    "Water stain": 2,
    "exposed rebar": 3,
}
TASK_NAMES = {idx: name for name, idx in TASK_VOCAB.items()}
AP_THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]

VARIANT_CONFIGS = {
    "origin": {
        "use_modified_code": False,
        "enable_task_prompt": False,
        "gate_init": None,
        "description": "Original SAM3 decoder baseline",
    },
    "modified_task_prompt_off": {
        "use_modified_code": True,
        "enable_task_prompt": False,
        "gate_init": None,
        "description": "Modified decoder structure with task prompt disabled",
    },
    "modified_small_gate": {
        "use_modified_code": True,
        "enable_task_prompt": True,
        "gate_init": -3.0,
        "description": "Modified decoder with weak random task injection",
    },
    "modified_large_gate": {
        "use_modified_code": True,
        "enable_task_prompt": True,
        "gate_init": 0.0,
        "description": "Modified decoder with strong random task injection",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANT_CONFIGS), required=True)
    parser.add_argument("--data-dir", default="data/original_data")
    parser.add_argument("--origin-root", default="sam3_origin")
    parser.add_argument("--modified-root", default="sam3_modified")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vis-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--multimask-output", action="store_true")
    parser.add_argument(
        "--score-mode",
        choices=["predicted_iou", "oracle_iou"],
        default="predicted_iou",
    )
    parser.add_argument("--load-from-hf", action="store_true")
    parser.add_argument(
        "--disable-task-sweep",
        action="store_true",
        help="Skip evaluating alternate task ids for task-prompt-enabled variants.",
    )
    return parser.parse_args()


def install_sam3_import_path(args: argparse.Namespace) -> Optional[tempfile.TemporaryDirectory]:
    config = VARIANT_CONFIGS[args.variant]
    repo_root = Path.cwd()
    origin_root = (repo_root / args.origin_root).resolve()
    modified_root = (repo_root / args.modified_root).resolve()

    if not config["use_modified_code"]:
        sys.path.insert(0, str(origin_root))
        return None

    temp_dir = tempfile.TemporaryDirectory(prefix="sam3_task_prompt_")
    temp_root = Path(temp_dir.name)
    shutil.copytree(origin_root / "sam3", temp_root / "sam3")
    shutil.copytree(
        modified_root / "sam3" / "sam",
        temp_root / "sam3" / "sam",
        dirs_exist_ok=True,
    )
    sys.path.insert(0, str(temp_root))
    return temp_dir


def freeze_model_parameters(model) -> None:
    for param in model.parameters():
        param.requires_grad = False
    model.eval()


def load_labelme_instances(json_path: Path, image_size: Tuple[int, int]) -> List[Dict]:
    width, height = image_size
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    instances = []
    for shape in data.get("shapes", []):
        label = shape.get("label")
        points = shape.get("points") or []
        if label not in TASK_VOCAB or len(points) < 3:
            continue

        mask_img = Image.new("L", (width, height), 0)
        polygon = [(float(x), float(y)) for x, y in points]
        ImageDraw.Draw(mask_img).polygon(polygon, outline=1, fill=1)
        gt_mask = np.asarray(mask_img, dtype=bool)
        if not gt_mask.any():
            continue

        ys, xs = np.where(gt_mask)
        box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)
        instances.append(
            {
                "label": label,
                "task_id": TASK_VOCAB[label],
                "box": box,
                "gt_mask": gt_mask,
            }
        )
    return instances


def iter_samples(data_dir: Path, limit: Optional[int]) -> Iterable[Tuple[Path, Path]]:
    pairs = []
    for json_path in sorted(data_dir.glob("*.json")):
        image_path = json_path.with_suffix(".jpg")
        if not image_path.exists():
            image_path = json_path.with_suffix(".png")
        if image_path.exists():
            pairs.append((image_path, json_path))
    return pairs[:limit] if limit is not None else pairs


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    union = np.logical_or(pred, gt).sum(dtype=np.float64)
    if union == 0:
        return 1.0
    inter = np.logical_and(pred, gt).sum(dtype=np.float64)
    return float(inter / union)


def mask_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum(dtype=np.float64)
    union = np.logical_or(pred, gt).sum(dtype=np.float64)
    pred_area = pred.sum(dtype=np.float64)
    gt_area = gt.sum(dtype=np.float64)
    iou = inter / union if union > 0 else 1.0
    dice = (2.0 * inter) / (pred_area + gt_area) if (pred_area + gt_area) > 0 else 1.0
    return {"iou": float(iou), "dice": float(dice)}


def compute_ap_metrics(ious: List[float]) -> Dict[str, float]:
    metrics = {}
    if not ious:
        metrics["ap50"] = 0.0
        metrics["ap75"] = 0.0
        metrics["map50_95"] = 0.0
        return metrics

    for thr in AP_THRESHOLDS:
        key = f"ap{int(round(thr * 100)):02d}"
        metrics[key] = float(np.mean([iou >= thr for iou in ious]))
    metrics["ap50"] = metrics["ap50"]
    metrics["ap75"] = metrics["ap75"]
    metrics["map50_95"] = float(np.mean([metrics[f"ap{int(round(thr * 100)):02d}"] for thr in AP_THRESHOLDS]))
    return metrics


def choose_mask(
    masks: np.ndarray,
    scores: np.ndarray,
    gt: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, int]:
    if masks.ndim == 2:
        return masks, 0
    if mode == "predicted_iou":
        idx = int(np.argmax(scores))
    else:
        idx = int(np.argmax([mask_iou(mask, gt) for mask in masks]))
    return masks[idx], idx


def overlay_mask(image: Image.Image, pred: np.ndarray, gt: np.ndarray, out_path: Path) -> None:
    rgb = np.asarray(image.convert("RGB")).copy()
    pred_only = np.logical_and(pred, np.logical_not(gt))
    gt_only = np.logical_and(gt, np.logical_not(pred))
    both = np.logical_and(pred, gt)
    rgb[gt_only] = (255, 64, 64)
    rgb[pred_only] = (64, 128, 255)
    rgb[both] = (64, 220, 120)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)


def overlay_task_diff(
    image: Image.Image,
    base_mask: np.ndarray,
    alt_mask: np.ndarray,
    out_path: Path,
) -> None:
    rgb = np.asarray(image.convert("RGB")).copy()
    base_only = np.logical_and(base_mask, np.logical_not(alt_mask))
    alt_only = np.logical_and(alt_mask, np.logical_not(base_mask))
    both = np.logical_and(base_mask, alt_mask)
    rgb[base_only] = (255, 170, 0)
    rgb[alt_only] = (0, 190, 255)
    rgb[both] = (120, 120, 120)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path)


def configure_decoder_variant(sam3_image_model, args: argparse.Namespace) -> Dict[str, Optional[float]]:
    config = VARIANT_CONFIGS[args.variant]
    decoder = sam3_image_model.inst_interactive_predictor.model.sam_mask_decoder
    settings = {
        "use_task_prompt": False,
        "gate_init": None,
        "gate_sigmoid": None,
    }
    if config["enable_task_prompt"]:
        hidden_dim = sam3_image_model.inst_interactive_predictor.model.hidden_dim
        decoder.enable_task_prompt(embed_dim=hidden_dim, gate_init=config["gate_init"])
        decoder.to(sam3_image_model.device)
        decoder.eval()
        gate_value = float(decoder.task_prompt_processor.gate.detach().cpu().item())
        settings["use_task_prompt"] = True
        settings["gate_init"] = gate_value
        settings["gate_sigmoid"] = float(torch.sigmoid(decoder.task_prompt_processor.gate.detach()).cpu().item())
    return settings


@torch.inference_mode()
def predict_masks_for_task_ids(
    sam3_image_model,
    inference_state: Dict,
    box: np.ndarray,
    task_ids: List[int],
    multimask_output: bool,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    inst_predictor = sam3_image_model.inst_interactive_predictor
    if inst_predictor is None:
        raise RuntimeError("Model was not built with enable_inst_interactivity=True")

    orig_h = inference_state["original_height"]
    orig_w = inference_state["original_width"]
    backbone_out = inference_state["backbone_out"]["sam2_backbone_out"]
    _, vision_feats, _, _ = inst_predictor.model._prepare_backbone_features(backbone_out)
    vision_feats[-1] = vision_feats[-1] + inst_predictor.model.no_mem_embed
    feats = [
        feat.permute(1, 2, 0).view(1, -1, *feat_size)
        for feat, feat_size in zip(
            vision_feats[::-1],
            inst_predictor._bb_feat_sizes[::-1],
        )
    ][::-1]

    inst_predictor._features = {
        "image_embed": feats[-1],
        "high_res_feats": feats[:-1],
    }
    inst_predictor._is_image_set = True
    inst_predictor._orig_hw = [(orig_h, orig_w)]

    try:
        mask_input, _, _, boxes = inst_predictor._prep_prompts(
            point_coords=None,
            point_labels=None,
            box=box,
            mask_logits=None,
            normalize_coords=True,
        )
        box_coords = boxes.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=boxes.device)
        box_labels = box_labels.repeat(boxes.size(0), 1)
        sparse_embeddings, dense_embeddings = inst_predictor.model.sam_prompt_encoder(
            points=(box_coords, box_labels),
            boxes=None,
            masks=mask_input,
        )
        high_res_features = [
            feat_level[0].unsqueeze(0)
            for feat_level in inst_predictor._features["high_res_feats"]
        ]
        decoder = inst_predictor.model.sam_mask_decoder
        results = {}
        for task_id in task_ids:
            decoder_kwargs = {}
            if getattr(decoder, "use_task_prompt", False):
                decoder_kwargs["task_ids"] = torch.tensor(
                    [task_id],
                    dtype=torch.long,
                    device=inst_predictor.device,
                )
            low_res_masks, iou_predictions, _, _ = decoder(
                image_embeddings=inst_predictor._features["image_embed"],
                image_pe=inst_predictor.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
                repeat_image=False,
                high_res_features=high_res_features,
                **decoder_kwargs,
            )
            masks = inst_predictor._transforms.postprocess_masks(low_res_masks, (orig_h, orig_w))
            masks = (masks > inst_predictor.mask_threshold).squeeze(0).detach().cpu().numpy()
            scores = iou_predictions.squeeze(0).detach().float().cpu().numpy()
            results[task_id] = (masks, scores)
        return results
    finally:
        inst_predictor._features = None
        inst_predictor._is_image_set = False


def summarize(rows: List[Dict], task_sweep_rows: List[Dict]) -> Dict:
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)

    def mean(items: List[Dict], key: str) -> float:
        return float(np.mean([x[key] for x in items])) if items else 0.0

    ious = [row["iou"] for row in rows]
    summary = {
        "num_instances": len(rows),
        "mean_iou": mean(rows, "iou"),
        "mean_dice": mean(rows, "dice"),
        **compute_ap_metrics(ious),
        "by_label": {
            label: {
                "num_instances": len(items),
                "mean_iou": mean(items, "iou"),
                "mean_dice": mean(items, "dice"),
                **compute_ap_metrics([item["iou"] for item in items]),
            }
            for label, items in sorted(by_label.items())
        },
    }

    if task_sweep_rows:
        summary["task_sweep"] = {
            "num_comparisons": len(task_sweep_rows),
            "mean_mask_iou_vs_assigned": mean(task_sweep_rows, "mask_iou_vs_assigned"),
            "mean_pixel_flip_ratio": mean(task_sweep_rows, "pixel_flip_ratio"),
            "mean_score_delta": mean(task_sweep_rows, "score_delta"),
        }
    return summary


def main() -> None:
    args = parse_args()
    config = VARIANT_CONFIGS[args.variant]
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    temp_dir = install_sam3_import_path(args)

    try:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        device = args.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        bpe_path = Path(args.origin_root) / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        model = build_sam3_image_model(
            bpe_path=str(bpe_path),
            device=device,
            checkpoint_path=args.checkpoint,
            load_from_HF=args.load_from_hf,
            enable_inst_interactivity=True,
        )
        freeze_model_parameters(model)
        decoder_settings = configure_decoder_variant(model, args)
        freeze_model_parameters(model)
        processor = Sam3Processor(model, device=device)

        rows = []
        task_sweep_rows = []
        data_dir = Path(args.data_dir)
        samples = list(iter_samples(data_dir, args.limit))
        do_task_sweep = config["enable_task_prompt"] and not args.disable_task_sweep

        for image_path, json_path in samples:
            image = Image.open(image_path).convert("RGB")
            state = processor.set_image(image)
            instances = load_labelme_instances(json_path, image.size)
            for inst_idx, instance in enumerate(instances):
                task_ids = [instance["task_id"]]
                if do_task_sweep:
                    task_ids = list(TASK_NAMES.keys())

                predictions = predict_masks_for_task_ids(
                    model,
                    state,
                    box=instance["box"],
                    task_ids=task_ids,
                    multimask_output=args.multimask_output,
                )
                base_masks, base_scores = predictions[instance["task_id"]]
                pred_mask, chosen_idx = choose_mask(
                    base_masks,
                    base_scores,
                    instance["gt_mask"],
                    args.score_mode,
                )
                metrics = mask_metrics(pred_mask, instance["gt_mask"])
                row = {
                    "image": image_path.name,
                    "json": json_path.name,
                    "instance_idx": inst_idx,
                    "label": instance["label"],
                    "task_id": instance["task_id"],
                    "task_name": TASK_NAMES[instance["task_id"]],
                    "chosen_mask_idx": chosen_idx,
                    "score": float(base_scores[chosen_idx]),
                    **metrics,
                }
                rows.append(row)

                if args.vis_dir is not None:
                    vis_name = (
                        f"{image_path.stem}_{inst_idx}_{instance['label'].replace(' ', '_')}"
                        f"_{args.variant}.jpg"
                    )
                    overlay_mask(
                        image,
                        pred_mask,
                        instance["gt_mask"],
                        Path(args.vis_dir) / "mask_overlay" / vis_name,
                    )

                if do_task_sweep:
                    for alt_task_id, (alt_masks, alt_scores) in predictions.items():
                        if alt_task_id == instance["task_id"]:
                            continue
                        alt_mask, alt_idx = choose_mask(
                            alt_masks,
                            alt_scores,
                            instance["gt_mask"],
                            args.score_mode,
                        )
                        task_sweep_rows.append(
                            {
                                "image": image_path.name,
                                "instance_idx": inst_idx,
                                "label": instance["label"],
                                "assigned_task_id": instance["task_id"],
                                "assigned_task_name": TASK_NAMES[instance["task_id"]],
                                "alt_task_id": alt_task_id,
                                "alt_task_name": TASK_NAMES[alt_task_id],
                                "assigned_mask_idx": chosen_idx,
                                "alt_mask_idx": alt_idx,
                                "assigned_score": float(base_scores[chosen_idx]),
                                "alt_score": float(alt_scores[alt_idx]),
                                "score_delta": float(alt_scores[alt_idx] - base_scores[chosen_idx]),
                                "mask_iou_vs_assigned": mask_iou(pred_mask, alt_mask),
                                "pixel_flip_ratio": float(np.mean(np.logical_xor(pred_mask, alt_mask))),
                                "alt_iou_vs_gt": mask_iou(alt_mask, instance["gt_mask"]),
                            }
                        )
                        if args.vis_dir is not None:
                            diff_name = (
                                f"{image_path.stem}_{inst_idx}_{instance['label'].replace(' ', '_')}"
                                f"_{TASK_NAMES[instance['task_id']].replace(' ', '_')}"
                                f"_vs_{TASK_NAMES[alt_task_id].replace(' ', '_')}.jpg"
                            )
                            overlay_task_diff(
                                image,
                                pred_mask,
                                alt_mask,
                                Path(args.vis_dir) / "task_diff" / args.variant / diff_name,
                            )

        result = {
            "variant": args.variant,
            "variant_description": config["description"],
            "data_dir": str(data_dir),
            "checkpoint": args.checkpoint,
            "multimask_output": args.multimask_output,
            "score_mode": args.score_mode,
            "frozen_backbone": True,
            "task_sweep_enabled": do_task_sweep,
            "decoder_settings": decoder_settings,
            "summary": summarize(rows, task_sweep_rows),
            "rows": rows,
            "task_sweep_rows": task_sweep_rows,
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        if rows:
            csv_path = output_path.with_suffix(".csv")
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        if task_sweep_rows:
            sweep_csv_path = output_path.with_name(output_path.stem + "_task_sweep.csv")
            with sweep_csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(task_sweep_rows[0].keys()))
                writer.writeheader()
                writer.writerows(task_sweep_rows)

        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
        print(f"Wrote {output_path}")
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
