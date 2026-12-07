#!/usr/bin/env python3
"""Evaluate original SAM1 with the decoder training metric path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


def find_project_root(script_path: Path) -> Path:
    for parent in script_path.resolve().parents:
        if (parent / "sam_defect").is_dir() and (parent / "sam1_origin").is_dir():
            return parent
    raise RuntimeError("Unable to locate the project root containing sam_defect and sam1_origin.")


PROJECT_ROOT = find_project_root(Path(__file__))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "sam1_origin") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "sam1_origin"))

from segment_anything import sam_model_registry

from sam_defect.decoder_ft.modules.datasets import SamInstanceDataset, collate_samples
from sam_defect.decoder_ft.modules.metrics import binary_metrics_from_logits
from sam_defect.decoder_ft.modules.utils import resolve_device, resolve_split_path, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate original SAM1 with train-time logic.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/archive/original_data"))
    parser.add_argument("--split_file", type=Path, default=Path("data/archive/splits_9/val.txt"))
    parser.add_argument("--sam_checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--model_type", default="vit_b")
    parser.add_argument("--prompt_type", choices=("point", "box"), default="box")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--box_jitter", action="store_true", help="Use the old jittered-box train prompt logic.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu_id", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def forward_batch(
    sam: torch.nn.Module,
    batch: list[dict],
    prompt_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = [sam.preprocess(sample["image"].squeeze(0).to(sam.device)) for sample in batch]
    input_images = torch.stack(images, dim=0)
    image_embeddings = sam.image_encoder(input_images)

    if prompt_type == "point":
        points = (
            torch.cat([sample["point_coords"] for sample in batch], dim=0).to(sam.device),
            torch.cat([sample["point_labels"] for sample in batch], dim=0).to(sam.device),
        )
        boxes = None
    else:
        points = None
        boxes = torch.cat([sample["box"] for sample in batch], dim=0).to(sam.device)

    sparse_embeddings, dense_embeddings = sam.prompt_encoder(
        points=points,
        boxes=boxes,
        masks=None,
    )

    decoder = sam.mask_decoder
    batch_size = sparse_embeddings.shape[0]
    output_tokens = torch.cat([decoder.iou_token.weight, decoder.mask_tokens.weight], dim=0)
    output_tokens = output_tokens.unsqueeze(0).expand(batch_size, -1, -1)
    tokens = torch.cat((output_tokens, sparse_embeddings), dim=1)

    src = image_embeddings + dense_embeddings
    pos_src = sam.prompt_encoder.get_dense_pe().expand(batch_size, -1, -1, -1)
    b, c, h, w = src.shape

    hs, src = decoder.transformer(src, pos_src, tokens)
    iou_token_out = hs[:, 0, :]
    mask_tokens_out = hs[:, 1 : (1 + decoder.num_mask_tokens), :]

    src = src.transpose(1, 2).view(b, c, h, w)
    upscaled_embedding = decoder.output_upscaling(src)
    hyper_in = torch.stack(
        [
            decoder.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :])
            for i in range(decoder.num_mask_tokens)
        ],
        dim=1,
    )
    b, c, h, w = upscaled_embedding.shape
    masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)
    iou_pred = decoder.iou_prediction_head(iou_token_out)

    return masks[:, 0:1, :, :], iou_pred[:, 0:1]


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device, args.gpu_id)

    sam = sam_model_registry[args.model_type](checkpoint=str(args.sam_checkpoint))
    sam.to(device=device)
    sam.eval()

    dataset = SamInstanceDataset(
        args.data_dir,
        resolve_split_path(args.split_file, "val"),
        args.prompt_type,
        sam.image_encoder.img_size,
        args.seed,
        enable_augmentation=False,
        box_jitter=args.box_jitter,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_samples,
        pin_memory=device.startswith("cuda"),
        persistent_workers=args.num_workers > 0,
    )

    totals = {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
    count = 0
    progress = tqdm(loader, desc="Original SAM train-logic val", dynamic_ncols=True)
    for batch in progress:
        mask_logits, _ = forward_batch(sam, batch, args.prompt_type)
        targets = torch.cat(
            [
                F.interpolate(
                    sample["target"].to(device),
                    size=mask_logits.shape[-2:],
                    mode="nearest",
                )
                for sample in batch
            ],
            dim=0,
        )
        metrics = binary_metrics_from_logits(mask_logits, targets)
        batch_size = len(batch)
        for key in totals:
            totals[key] += metrics[key] * batch_size
        count += batch_size
        progress.set_postfix(
            iou=f"{totals['iou'] / max(count, 1):.4f}",
            dice=f"{totals['dice'] / max(count, 1):.4f}",
        )

    print(f"Samples: {count}")
    for key, value in totals.items():
        print(f"{key}: {value / max(count, 1):.6f}")


if __name__ == "__main__":
    main()
