"""Streaming population moments of the two spatial routing probabilities."""

import csv
from pathlib import Path

import torch

from yolo_detector.yolo.yolo.sfs import SpatialRouter


class RouterStats:
    fields = ("snake_mean", "spiral_mean", "snake_std", "spiral_std", "entropy_nats")

    def __init__(self):
        self.count = 0
        self.totals = None

    @torch.no_grad()
    def update(self, probabilities: torch.Tensor) -> None:
        """Accumulate N×2 probabilities, retaining only five sums on the source device."""
        if not probabilities.numel():
            return
        p = probabilities.detach().reshape(-1, 2)
        variance, mean = torch.var_mean(p, dim=0, correction=0)
        entropy = -torch.special.xlogy(p, p).sum() / len(p)
        mean = mean.double()
        sums = torch.cat((mean, variance.double() + mean.square(), entropy.reshape(1))) * len(p)
        self.totals = sums if self.totals is None else self.totals + sums
        self.count += len(p)

    def merge(self, other: "RouterStats") -> None:
        if other.count:
            self.totals = other.totals if self.totals is None else self.totals + other.totals
            self.count += other.count

    def result(self) -> dict:
        if not self.count:
            return dict.fromkeys(self.fields)
        values = self.totals / self.count
        std = (values[2:4] - values[:2].square()).clamp_min(0).sqrt()
        return dict(zip(self.fields, torch.cat((values[:2], std, values[4:])).tolist(), strict=True))


def start_router_epoch(trainer) -> None:
    # Ultralytics can restart the first epoch after reducing the batch size on OOM.
    if getattr(trainer, "router_handle", None) is not None:
        trainer.router_handle.remove()
    router, = [module for module in trainer.model.modules() if isinstance(module, SpatialRouter)]
    trainer.router_stats = RouterStats()

    def observe(module, inputs, gates):
        if module.training and torch.is_grad_enabled():
            trainer.router_stats.update(gates.movedim(1, -1))

    # The router runs once after all checkpointed sampling chunks have returned.
    trainer.router_handle = router.register_forward_hook(observe)


def finish_router_epoch(trainer) -> None:
    trainer.router_handle.remove()
    trainer.router_handle = None
    stats = trainer.router_stats
    if not stats.count:
        raise RuntimeError("No training router positions observed during this epoch")
    with (Path(trainer.save_dir) / "router_stats.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("epoch", *stats.fields))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow({"epoch": trainer.epoch + 1, **stats.result()})
