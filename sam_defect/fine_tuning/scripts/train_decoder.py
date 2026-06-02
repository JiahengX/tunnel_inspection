#!/usr/bin/env python3
"""Fine-tune only the SAM1 mask decoder on tunnel defect instances."""

from __future__ import annotations

import argparse
import random
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "sam1_origin") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "sam1_origin"))

from segment_anything.utils.transforms import ResizeLongestSide

from scripts.eval_sam1 import (
    find_image_path,
    load_instances,
    point_prompt_from_mask,
    polygon_to_mask,
    read_split,
)
from sam_defect.fine_tuning.models.sam1_decoder_ft import Sam1DecoderFineTuner
from sam_defect.fine_tuning.modules.checkpoint import save_decoder_checkpoint
from sam_defect.fine_tuning.modules.losses import BCEWithDiceLoss
from sam_defect.fine_tuning.modules.metrics import binary_metrics_from_logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SAM1 mask decoder.")
    parser.add_argument("--sam_checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--data_dir", type=Path, default=Path("data/original_data"))
    parser.add_argument("--train_dir", type=Path, default=Path("data/splits/train.txt"))
    parser.add_argument("--val_dir", type=Path, default=Path("data/splits/val.txt"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/sam1_decoder_ft"))
    parser.add_argument("--prompt_type", choices=("point", "box"), required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_split_path(path: Path, split_name: str) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        return path / f"{split_name}.txt"
    txt_path = path.with_suffix(".txt")
    if txt_path.exists():
        return txt_path
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; falling back to CPU.", stacklevel=2)
        return "cpu"
    return device


def mask_to_jittered_box(
    mask: np.ndarray,
    rng: random.Random,
    max_jitter: int = 10,
) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Cannot create a box prompt from an empty mask.")

    height, width = mask.shape
    x1 = int(xs.min()) - rng.randint(0, max_jitter)
    y1 = int(ys.min()) - rng.randint(0, max_jitter)
    x2 = int(xs.max()) + rng.randint(0, max_jitter)
    y2 = int(ys.max()) + rng.randint(0, max_jitter)
    return np.asarray(
        [
            np.clip(x1, 0, width - 1),
            np.clip(y1, 0, height - 1),
            np.clip(x2, 0, width - 1),
            np.clip(y2, 0, height - 1),
        ],
        dtype=np.float32,
    )


class SamInstanceDataset(Dataset):
    """Labelme defect instances prepared as SAM promptable segmentation samples."""

    def __init__(
        self,
        data_dir: Path,
        split_file: Path,
        prompt_type: str,
        image_size: int,
        seed: int,
    ) -> None:
        self.data_dir = data_dir
        self.prompt_type = prompt_type
        self.transform = ResizeLongestSide(image_size)
        self.rng = random.Random(seed)
        self.samples = self._collect_samples(split_file)

    def _collect_samples(self, split_file: Path) -> list[dict]:
        samples: list[dict] = []
        for basename in read_split(split_file):
            image_path = find_image_path(self.data_dir, basename)
            if image_path is None:
                warnings.warn(f"Missing image for split entry {basename}", stacklevel=2)
                continue

            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                warnings.warn(f"Failed to read image {image_path}", stacklevel=2)
                continue

            height, width = image_bgr.shape[:2]
            for instance in load_instances(self.data_dir, basename, image_path.name, width, height):
                mask = polygon_to_mask(instance.polygon_points, height, width)
                if int(mask.sum()) == 0:
                    warnings.warn(
                        f"Skip empty mask: {instance.json_name} instance {instance.instance_id}",
                        stacklevel=2,
                    )
                    continue
                samples.append(
                    {
                        "image_path": image_path,
                        "instance": instance,
                        "height": height,
                        "width": width,
                    }
                )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image_bgr = cv2.imread(str(sample["image_path"]), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to read image {sample['image_path']}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]
        instance = sample["instance"]
        mask = polygon_to_mask(instance.polygon_points, height, width)
        if int(mask.sum()) == 0:
            raise ValueError(f"Empty mask for {instance.json_name} instance {instance.instance_id}")

        transformed_image = self.transform.apply_image(image_rgb)
        image_tensor = torch.as_tensor(transformed_image, dtype=torch.float32).permute(2, 0, 1)
        target = torch.as_tensor(mask[None, None, :, :], dtype=torch.float32)

        item = {
            "image": image_tensor.unsqueeze(0),
            "target": target,
            "original_size": (height, width),
            "class_name": instance.class_name,
        }

        if self.prompt_type == "point":
            point_coords, point_labels = point_prompt_from_mask(mask)
            point_coords = self.transform.apply_coords(point_coords, (height, width))
            item["point_coords"] = torch.as_tensor(point_coords[None, :, :], dtype=torch.float32)
            item["point_labels"] = torch.as_tensor(point_labels[None, :], dtype=torch.int64)
        else:
            box = mask_to_jittered_box(mask, self.rng)
            box = self.transform.apply_boxes(box[None, :], (height, width))
            item["box"] = torch.as_tensor(box, dtype=torch.float32)

        return item


def collate_samples(batch: list[dict]) -> list[dict]:
    return batch


def run_epoch(
    model: Sam1DecoderFineTuner,
    loader: DataLoader,
    criterion: BCEWithDiceLoss,
    optimizer: torch.optim.Optimizer | None,
    prompt_type: str,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.sam.mask_decoder.train(mode=is_train)
    metric_totals = {"loss": 0.0, "iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
    count = 0

    for batch in loader:
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        batch_loss = None
        batch_metrics = {key: 0.0 for key in metric_totals}
        for sample in batch:
            kwargs = {}
            if prompt_type == "point":
                kwargs["point_coords"] = sample["point_coords"]
                kwargs["point_labels"] = sample["point_labels"]
            else:
                kwargs["box"] = sample["box"]

            mask_logits, _ = model.forward_single(
                transformed_image=sample["image"],
                original_size=sample["original_size"],
                multimask_output=False,
                **kwargs,
            )
            loss = criterion(mask_logits, sample["target"].to(model.device))
            batch_loss = loss if batch_loss is None else batch_loss + loss
            metrics = binary_metrics_from_logits(mask_logits, sample["target"].to(model.device))

            batch_metrics["loss"] += float(loss.detach().item())
            for key, value in metrics.items():
                batch_metrics[key] += value

        batch_size = len(batch)
        if batch_loss is not None and is_train:
            (batch_loss / batch_size).backward()
            optimizer.step()

        for key in metric_totals:
            metric_totals[key] += batch_metrics[key]
        count += batch_size

    return {key: value / max(count, 1) for key, value in metric_totals.items()}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = Sam1DecoderFineTuner(args.sam_checkpoint, args.model_type, device=device)
    total, trainable, ratio = model.parameter_summary()
    print(f"Total parameters: {total}")
    print(f"Trainable parameters: {trainable}")
    print(f"Trainable ratio: {ratio:.6f}")

    image_size = model.sam.image_encoder.img_size
    train_dataset = SamInstanceDataset(
        args.data_dir,
        resolve_split_path(args.train_dir, "train"),
        args.prompt_type,
        image_size,
        args.seed,
    )
    val_dataset = SamInstanceDataset(
        args.data_dir,
        resolve_split_path(args.val_dir, "val"),
        args.prompt_type,
        image_size,
        args.seed + 1,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_samples,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_samples,
    )

    criterion = BCEWithDiceLoss()
    optimizer = torch.optim.AdamW(
        model.sam.mask_decoder.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_iou = -1.0
    best_path = args.output_dir / "best_decoder.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, args.prompt_type)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, criterion, None, args.prompt_type)

        if val_metrics["iou"] > best_iou:
            best_iou = val_metrics["iou"]
            save_decoder_checkpoint(
                best_path,
                model.sam.mask_decoder,
                epoch=epoch,
                val_iou=best_iou,
                prompt_type=args.prompt_type,
            )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_iou={val_metrics['iou']:.4f} | "
            f"val_dice={val_metrics['dice']:.4f}"
        )


if __name__ == "__main__":
    main()
