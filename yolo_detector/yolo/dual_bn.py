"""Scoped L23 BN experiments. All moments are accumulated outside the model."""
from contextlib import ExitStack, contextmanager
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox

from yolo_detector.yolo.evaluator import _dataset_split
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.yolo.sfs import DualSourceSFS


class Moments:
    """Chan merge of (count, mean, sum of squared deviations), per channel."""

    def __init__(self):
        self.n = 0

    def add(self, values):
        var, mean = torch.var_mean(values.double(), dim=0, correction=0)
        n = len(values)
        self.merge(n, mean.cpu().numpy(), var.cpu().numpy() * n)

    def merge(self, n, mean, m2):
        if not self.n:
            self.mean, self.m2 = np.array(mean), np.array(m2)
        else:
            delta = np.asarray(mean) - self.mean
            self.m2 += m2 + delta**2 * (self.n * n / (self.n + n))
            self.mean += delta * (n / (self.n + n))
        self.n += n

    def state(self):
        return self.n, self.mean.tolist(), self.m2.tolist()

    def running(self):
        if self.n < 2:
            raise ValueError("Insufficient BN elements")
        return self.mean.tolist(), (self.m2 / (self.n - 1)).tolist()


def train_images(data, evaluation, limit, seed):
    paths, _ = _dataset_split(data, "train")
    excluded = {p for yaml in (data, evaluation) for split in ("val", "test")
                for p in _dataset_split(yaml, split)[0]}
    if not paths or len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Expected nonempty, unique train split")
    if ({p.resolve() for p in excluded} & {p.resolve() for p in paths}
            or {p.stem.casefold() for p in excluded} & {p.stem.casefold() for p in paths}):
        raise ValueError("Calibration train overlaps val/test")
    paths.sort()
    random.Random(seed).shuffle(paths)
    return paths[:limit]


class KeyProbe:
    def __init__(self, layer, mode="A", calibration=None):
        self.sfs = layer.snake_sfs
        if not isinstance(self.sfs, DualSourceSFS) or mode not in "ABCD":
            raise ValueError("Expected DualSourceSFS and A/B/C/D")
        self.layer, self.mode, self.stats = layer, mode, calibration
        self.bn = self.sfs.key_conv[1]
        if not isinstance(self.bn, torch.nn.BatchNorm2d) or layer.training or self.bn.training:
            raise ValueError("Expected unfused eval Key BN")
        self.original = [t.detach().cpu().tolist() for t in (self.bn.running_mean, self.bn.running_var)]
        self.features = {}

    def start(self, module, inputs):
        p3, p2 = inputs[0]
        self.shapes = dict(P2=p2.shape[-2:], P3=p3.shape[-2:])
        self.calls = []
        self.features.clear()

    def switch(self, bn, inputs, output):
        x, = inputs
        source = ("P2", "P3")[len(self.calls)]
        if x.shape[-2:] != self.shapes[source] or x.shape[0] != 1:
            raise RuntimeError("Unexpected shared BN call order or batch")
        self.calls.append(source)
        if self.mode == "D":
            output = F.batch_norm(x, None, None, bn.weight, bn.bias, True, 0., bn.eps)
        elif self.mode in ("B", "C"):
            mean, var = self.stats["shared" if self.mode == "B" else source]
            output = F.batch_norm(x, x.new_tensor(mean), x.new_tensor(var), bn.weight, bn.bias, False, 0., bn.eps)
        self.features[source, "input"] = x.detach()
        self.features[source, "bn"] = output.detach().clone()
        return output

    def tokens(self, module, inputs, output):
        source = self.calls[-1]
        stage = "ln" if module is self.sfs.key_norm else "value"
        self.features[source, stage] = output.detach().transpose(1, 2).unflatten(2, self.shapes[source])

    def router(self, module, inputs, output):
        for name, t in zip(("snake", "spiral", "gates"), (*inputs, output), strict=True):
            self.features["P2", name] = t.detach()
        self.features["P2", "entropy"] = -(output * output.clamp_min(1e-30).log()).sum(1, keepdim=True)

    def residual(self, layer, inputs, output):
        base = inputs[0][2]
        self.features["P2", "base"] = base.detach()
        self.features["P2", "residual"] = (output - base).detach()

    @contextmanager
    def observe(self, calibration=False):
        with ExitStack() as handles:
            handles.enter_context(self.sfs.register_forward_pre_hook(self.start))
            handles.enter_context(self.bn.register_forward_hook(self.switch))
            if not calibration:
                for module in (self.sfs.key_norm, self.sfs.value_proj):
                    handles.enter_context(module.register_forward_hook(self.tokens))
                handles.enter_context(self.sfs.router.register_forward_hook(self.router))
                handles.enter_context(self.layer.register_forward_hook(self.residual))
            yield self

    def measure(self, shape, pad, content):
        if self.calls != ["P2", "P3"]:
            raise RuntimeError("Missing Key source")
        result = {}
        for (source, stage), feature in self.features.items():
            h, w = feature.shape[-2:]
            y, x = [(torch.arange(n, device=feature.device) + .5) * size / n
                    for n, size in zip((h, w), shape)]
            left, top = pad
            mask = ((y >= top) & (y < top + content[0]))[:, None] & ((x >= left) & (x < left + content[1]))
            values = feature[0].permute(1, 2, 0)
            for region, data in (("all", values.flatten(0, 1)), ("valid", values[mask])):
                if len(data):
                    moments = Moments()
                    moments.add(data)
                    result[f"{region}/{source}/{stage}"] = moments.state()
        self.features.clear()
        return result


@torch.inference_mode()
def calibrate(path, images, device):
    model = load_yolo(path).model.float().to(device).eval()
    probe = KeyProbe(model.model[23])
    mean, var = np.array(probe.original, dtype=np.float64)
    count, momentum = int(probe.bn.num_batches_tracked), probe.bn.momentum
    totals = {name: Moments() for name in ("P2", "P3")}
    letterbox = LetterBox(new_shape=(960, 960), auto=False)
    with probe.observe(calibration=True):
        for image in images:
            bgr = cv2.imread(str(image))
            if bgr is None:
                raise ValueError(image)
            rgb = letterbox(image=bgr)[:, :, ::-1].copy()
            model(torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device).float() / 255)
            if probe.calls != ["P2", "P3"]:
                raise RuntimeError("Missing BN call")
            for name in probe.calls:
                batch = Moments()
                batch.add(probe.features[name, "input"].flatten(2)[0].T)
                totals[name].merge(batch.n, batch.mean, batch.m2)
                count += 1
                fraction = momentum if momentum is not None else 1 / count
                mean += fraction * (batch.mean - mean)
                var += fraction * (batch.m2 / (batch.n - 1) - var)
    return dict(original=probe.original, shared=[mean.tolist(), var.tolist()], momentum=momentum,
                initial_calls=int(probe.bn.num_batches_tracked), eps=probe.bn.eps,
                elements={k: v.n for k, v in totals.items()}, **{k: v.running() for k, v in totals.items()})
