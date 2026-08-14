"""Compatibility import for the former synchronous pipeline module."""

from pipelines.vision.pipeline.vision_pipeline import SyncYoloSamPipeline, VisionPipeline

__all__ = ["SyncYoloSamPipeline", "VisionPipeline"]
