"""Synchronized full-batch wall-clock latency, excluding disk I/O."""
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from yolo_detector.scripts.eval_conf_sweep import _dataset_split, sha256
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.yolo.sfs import ResidualSnakeSFS


def timed(fn, device, batch, warmup, iterations):
    cuda = device.type == "cuda"
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(iterations):
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return dict(mean_ms=float(np.mean(times)), p50_ms=float(np.percentile(times, 50)),
                p95_ms=float(np.percentile(times, 95)), fps=float(1000 * batch / np.mean(times)),
                peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if cuda else None)


@torch.inference_mode()
def measure(args, name, path):
    device = torch.device(args.device)
    half = args.precision == "fp16"
    if half and device.type != "cuda":
        raise ValueError("FP16 benchmark requires CUDA")
    paths, _ = _dataset_split(args.data, "val")
    files = [paths[i % len(paths)] for i in range(args.batch)]
    frames = [cv2.imread(str(p)) for p in files]
    if any(frame is None for frame in frames):
        raise ValueError("Unreadable benchmark input")
    wrapper = load_yolo(path)
    model = wrapper.model
    # Ultralytics strips requires_grad when saving final checkpoints. Default
    # training re-enables floating parameters except the fixed DFL projection.
    alphas = [float(m.alpha) for m in model.modules() if isinstance(m, ResidualSnakeSFS)]
    row = dict(model=name, alpha=alphas[0] if len(alphas) == 1 else None, parameters=sum(p.numel() for p in model.parameters()),
               trainable_parameters=sum(p.numel() for k,p in model.named_parameters()
                                        if p.is_floating_point() and ".dfl" not in k),
               checkpoint_bytes=Path(path).stat().st_size,
               hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
               input_sha256=",".join(map(sha256, files)))
    # Count before inference fusion, on one image regardless of timing batch.
    x = torch.zeros(1, 3, args.imgsz, args.imgsz)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
        model.eval()(x)
    events = prof.key_averages()
    row["partial_gflops"] = sum(e.flops for e in events)/1e9
    row["counted_ops"] = ",".join(sorted(e.key for e in events if e.flops))

    def predict():
        return wrapper.predict(frames, imgsz=args.imgsz, batch=args.batch, rect=False, conf=.15,
                               iou=.5, device=str(device), quantize=16 if half else None, verbose=False, save=False)

    predict()  # initialize and fuse once, outside both timers
    predictor = wrapper.predictor
    if predictor.model.fp16 != half:
        raise RuntimeError("Backend did not honor requested precision")
    tensor = predictor.preprocess(frames)
    for scope, fn in (("forward", lambda: predictor.model(tensor)), ("end_to_end", predict)):
        metrics = timed(fn, device, args.batch, args.warmup, args.iterations)
        row.update({f"{scope}_{k}":v for k,v in metrics.items()})
    return row
