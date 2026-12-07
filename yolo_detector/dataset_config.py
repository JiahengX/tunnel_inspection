"""Paths and class definitions for the three-class YOLO dataset."""

from pathlib import Path

import yaml


SOURCE_DATA_DIR = Path("data/current/data")
SOURCE_SPLIT_DIR = Path("data/current/splits")
ORIGINAL_DATASET_DIR = Path("data/derived/yolo/original")
AUGMENTED_DATASET_DIR = Path("data/derived/yolo/augmented")
AUGMENTED_DATA_YAML = AUGMENTED_DATASET_DIR / "data.yaml"
CLASS_NAMES = ("Crack", "Spalling", "Water stain")
SPLITS = ("train", "val", "test")


def read_class_names(dataset_dir: Path) -> tuple[str, ...]:
    config_path = dataset_dir / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    names = config.get("names") if isinstance(config, dict) else None
    if isinstance(names, dict) and names == dict(enumerate(CLASS_NAMES)):
        return CLASS_NAMES
    if isinstance(names, list) and tuple(names) == CLASS_NAMES:
        return CLASS_NAMES
    raise ValueError(f"{config_path}: expected class IDs 0–2 for {', '.join(CLASS_NAMES)}")


def write_data_yaml(output_dir: Path) -> None:
    config = {
        "path": str(output_dir.resolve()),
        **{split: f"images/{split}" for split in SPLITS},
        "names": dict(enumerate(CLASS_NAMES)),
    }
    (output_dir / "data.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
