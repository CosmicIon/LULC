"""Reproducibility, configuration, and cloud environment path utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

try:
    import torch
except ImportError:  # pragma: no cover - optional in pure-CPU scripts
    torch = None


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True


def detect_environment() -> str:
    """Detect runtime environment: 'kaggle', 'colab', or 'local'."""
    if os.path.exists("/kaggle/working"):
        return "kaggle"
    if "COLAB_GPU" in os.environ or os.path.exists("/content"):
        return "colab"
    return "local"


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(
    cfg: Dict[str, Any],
    repo_root: str | Path = ".",
    drive_root: str | Path | None = None,
) -> Dict[str, Path]:
    """Resolve dataset, split, cache, and output paths for Kaggle, Colab, or local."""
    env = detect_environment()
    repo_root = Path(repo_root).resolve()
    paths_cfg = cfg["paths"]

    # Locate DeepGlobe dataset root
    kaggle_candidates = [
        Path(paths_cfg["kaggle_input"]),
        Path("/kaggle/input/deepglobe-land-cover-classification-dataset"),
        Path("/kaggle/input/datasets/balraj98/deepglobe-land-cover-classification-dataset"),
    ]
    local_candidate = repo_root / paths_cfg["local_dataset"]

    dataset_root: Path | None = None
    if env == "kaggle":
        for cand in kaggle_candidates:
            if (cand / "metadata.csv").exists():
                dataset_root = cand
                break
        if dataset_root is None:
            # Fallback search inside /kaggle/input for mounted dataset variants
            for meta in Path("/kaggle/input").rglob("metadata.csv"):
                if (meta.parent / "class_dict.csv").exists():
                    dataset_root = meta.parent
                    break
    elif local_candidate.exists():
        dataset_root = local_candidate

    if dataset_root is None:
        dataset_root = local_candidate

    # Persistent writable root for tiles & outputs
    if env == "kaggle":
        work_root = Path("/kaggle/working")
    elif env == "colab" and drive_root is not None:
        work_root = Path(drive_root)
    else:
        work_root = repo_root

    outputs_dir = work_root / paths_cfg["outputs_dir"]
    tiles_dir = work_root / paths_cfg["processed_tiles_dir"]
    splits_dir = repo_root / "data" / "splits"

    return {
        "env": Path(env),
        "repo_root": repo_root,
        "dataset_root": dataset_root,
        "work_root": work_root,
        "splits_csv": repo_root / paths_cfg["splits_csv"],
        "split_summary_json": repo_root / paths_cfg["split_summary_json"],
        "class_weights_json": repo_root / paths_cfg["class_weights_json"],
        "splits_dir": splits_dir,
        "tiles_dir": tiles_dir,
        "outputs_dir": outputs_dir,
    }
