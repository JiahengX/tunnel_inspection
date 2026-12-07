#!/usr/bin/env python3
"""Fine-tune SAM1 image encoder high-level layers with the original decoder."""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "sam1_origin") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "sam1_origin"))

from sam_defect.encoder_ft.models.sam1_encoder_ft import Sam1EncoderFineTuner
from sam_defect.encoder_ft.modules.checkpoint import (
    load_training_checkpoint,
    save_encoder_ft_checkpoint,
    save_training_checkpoint,
)
from sam_defect.encoder_ft.modules.engine import run_epoch
from sam_defect.encoder_ft.modules.freezing import (
    build_encoder_ft_param_groups,
    print_trainable_parameter_names,
)
from sam_defect.decoder_ft.modules.datasets import SamInstanceDataset, collate_samples
from sam_defect.decoder_ft.modules.losses import (
    BCEWithDiceContourLoss,
    BCEWithDiceLoss,
    InstanceBCEDiceBoundaryLoss,
)
from sam_defect.decoder_ft.modules.tensorboard import (
    create_tensorboard_writer,
    log_epoch_metrics,
)
from sam_defect.decoder_ft.modules.utils import resolve_device, resolve_split_path, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune SAM1 image encoder high-level layers.")
    parser.add_argument("--sam_checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--train_dir", type=Path, default=Path("data/archive/splits/train.txt"))
    parser.add_argument("--val_dir", type=Path, default=Path("data/archive/splits/val.txt"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/checkpoint/encoder_ft"))
    parser.add_argument("--prompt_type", choices=("point", "box"), required=True)
    parser.add_argument("--train_last_n", type=int, default=3)
    parser.add_argument("--train_neck", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--loss_type",
        choices=("bce_dice", "bce_dice_contour", "instance_bce_dice"),
        default="bce_dice",
    )
    parser.add_argument("--contour_loss_weight", type=float, default=0.2)
    parser.add_argument("--bce_pos_weight", type=float, default=1.0)
    parser.add_argument("--loss_space", type=int, choices=(256, 1024), default=256)
    parser.add_argument("--use_weighted_sampler", action="store_true")
    parser.add_argument("--use_augmentation", action="store_true")
    parser.add_argument("--warmup_aug_epochs", type=int, default=5)
    parser.add_argument("--small_crop_prob", type=float, default=0.6)
    parser.add_argument("--sample_weight_alpha", type=float, default=0.5)
    parser.add_argument("--max_sample_weight", type=float, default=5.0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--image_encoder_lr", type=float, default=1e-5)
    parser.add_argument("--lr_schedule", choices=("none", "step"), default="none")
    parser.add_argument("--lr_decay_epoch", type=int, default=10)
    parser.add_argument("--lr_after_decay", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a checkpoint path.")
    parser.add_argument(
        "--auto_resume",
        action="store_true",
        help="Resume from output_dir/last_checkpoint.pt when it exists.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=None,
        help="CUDA GPU ID for this training process, for example 0, 1, or 2.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", type=Path, default=None)
    parser.add_argument(
        "--monitor_interval",
        type=int,
        default=1,
        help="Log trainable parameter update ratios to TensorBoard every N train batches.",
    )
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=10,
        help="Stop training after N consecutive epochs without val loss improvement. Set 0 to disable.",
    )
    return parser.parse_args()


def build_loader(
    dataset: SamInstanceDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    sampler: WeightedRandomSampler | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False if sampler is not None else shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_samples,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def build_weighted_sampler(dataset: SamInstanceDataset, seed: int) -> WeightedRandomSampler:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(dataset.sample_weights(), dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def build_criterion(args: argparse.Namespace) -> torch.nn.Module:
    loss_type = args.loss_type
    if loss_type == "bce_dice":
        return BCEWithDiceLoss()
    if loss_type == "bce_dice_contour":
        return BCEWithDiceContourLoss(contour_weight=args.contour_loss_weight)
    if loss_type == "instance_bce_dice":
        return InstanceBCEDiceBoundaryLoss(
            pos_weight=args.bce_pos_weight,
            boundary_weight=0.0,
            bce_reduction="full",
        )
    raise ValueError(f"Unsupported loss type: {loss_type}")


def set_epoch_learning_rate(optimizer: torch.optim.Optimizer, args: argparse.Namespace, epoch: int) -> float:
    if args.lr_schedule == "step" and epoch > args.lr_decay_epoch:
        lr = args.lr_after_decay
    else:
        lr = args.image_encoder_lr
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device, args.gpu_id)
    print(f"Training device: {device}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = Sam1EncoderFineTuner(
        args.sam_checkpoint,
        args.model_type,
        device=device,
        train_last_n=args.train_last_n,
        train_neck=args.train_neck,
    )
    total, trainable, ratio = model.parameter_summary()
    print(f"Total parameters: {total}")
    print(f"Trainable parameters: {trainable}")
    print(f"Trainable ratio: {ratio:.6f}")
    print_trainable_parameter_names(model)

    image_size = model.sam.image_encoder.img_size
    print("Building train dataset...")
    train_dataset = SamInstanceDataset(
        args.data_dir,
        resolve_split_path(args.train_dir, "train"),
        args.prompt_type,
        image_size,
        args.seed,
        enable_augmentation=args.use_augmentation,
        warmup_aug_epochs=args.warmup_aug_epochs,
        small_crop_prob=args.small_crop_prob,
        sample_weight_alpha=args.sample_weight_alpha,
        max_sample_weight=args.max_sample_weight,
    )
    print(f"Train samples: {len(train_dataset)}")

    print("Building val dataset...")
    val_dataset = SamInstanceDataset(
        args.data_dir,
        resolve_split_path(args.val_dir, "val"),
        args.prompt_type,
        image_size,
        args.seed + 1,
        enable_augmentation=False,
        sample_weight_alpha=args.sample_weight_alpha,
        max_sample_weight=args.max_sample_weight,
    )
    print(f"Val samples: {len(val_dataset)}")

    pin_memory = device.startswith("cuda")
    train_sampler = build_weighted_sampler(train_dataset, args.seed) if args.use_weighted_sampler else None
    train_loader = build_loader(
        train_dataset,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        sampler=train_sampler,
    )
    val_loader = build_loader(
        val_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    criterion = build_criterion(args)
    optimizer = torch.optim.AdamW(
        build_encoder_ft_param_groups(
            model.sam,
            image_encoder_lr=args.image_encoder_lr,
            train_last_n=args.train_last_n,
        ),
        weight_decay=args.weight_decay,
    )

    use_amp = bool(args.amp and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    if args.amp and not use_amp:
        warnings.warn("AMP was requested but CUDA is unavailable; running without AMP.", stacklevel=2)

    best_path = args.output_dir / "best_encoder_ft.pt"
    last_path = args.output_dir / "last_checkpoint.pt"
    writer = create_tensorboard_writer(args.output_dir, args.log_dir)
    start_epoch = 1
    best_iou = -1.0
    best_val_loss = float("inf")
    early_stop_wait = 0

    resume_path = args.resume
    if resume_path is None and args.auto_resume and last_path.exists():
        resume_path = last_path
    elif resume_path is None and args.auto_resume:
        print(f"Auto resume requested, but checkpoint not found: {last_path}")
    elif resume_path is None and last_path.exists():
        print(f"Found checkpoint but resume is disabled: {last_path}")

    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        start_epoch, best_iou = load_training_checkpoint(
            resume_path,
            model,
            optimizer,
            scaler,
            device,
        )
        print(f"Resumed from {resume_path}")
        print(f"Start epoch: {start_epoch}")
        print(f"Best IoU so far: {best_iou:.4f}")

    print("Start training...")
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            current_lr = set_epoch_learning_rate(optimizer, args, epoch)
            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                args.prompt_type,
                epoch,
                scaler=scaler,
                use_amp=use_amp,
                writer=writer,
                monitor_interval=args.monitor_interval,
                track_class_counts=args.use_weighted_sampler,
                loss_space=args.loss_space,
            )
            sampled_class_counts = train_metrics.pop("class_counts", None)
            with torch.no_grad():
                val_metrics = run_epoch(
                    model,
                    val_loader,
                    criterion,
                    None,
                    args.prompt_type,
                    epoch,
                    scaler=None,
                    use_amp=use_amp,
                    loss_space=args.loss_space,
                )

            if val_metrics["iou"] > best_iou:
                best_iou = val_metrics["iou"]
                save_encoder_ft_checkpoint(
                    best_path,
                    model,
                    epoch=epoch,
                    val_iou=best_iou,
                    prompt_type=args.prompt_type,
                    train_last_n=args.train_last_n,
                    train_neck=args.train_neck,
                    loss_type=args.loss_type,
                    loss_space=args.loss_space,
                )

            save_training_checkpoint(
                last_path,
                model,
                optimizer,
                scaler,
                epoch=epoch,
                best_iou=best_iou,
                prompt_type=args.prompt_type,
                train_last_n=args.train_last_n,
                train_neck=args.train_neck,
                loss_type=args.loss_type,
                loss_space=args.loss_space,
            )
            log_epoch_metrics(writer, train_metrics, val_metrics, optimizer, best_iou, epoch)

            val_loss = float(val_metrics["loss"])
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_wait = 0
            else:
                early_stop_wait += 1

            if sampled_class_counts is not None:
                print(f"Epoch {epoch}:")
                for class_name in ("Water stain", "Crack", "Spalling"):
                    print(f"{class_name}: {sampled_class_counts.get(class_name, 0)}")

            print(
                f"Epoch {epoch:03d} | "
                f"lr={current_lr:.2e} | "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"val_iou={val_metrics['iou']:.4f} | "
                f"val_dice={val_metrics['dice']:.4f}"
            )
            print(f"Last checkpoint saved to: {last_path}")
            if args.early_stop_patience > 0 and early_stop_wait >= args.early_stop_patience:
                print(
                    f"Early stopping triggered: val_loss did not improve for "
                    f"{args.early_stop_patience} consecutive epochs."
                )
                break
    finally:
        writer.close()


if __name__ == "__main__":
    main()
