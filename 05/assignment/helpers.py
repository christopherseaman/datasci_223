"""Read the fixed classroom split and flatten images for scikit-learn."""

from pathlib import Path

import numpy as np


def load_split(name):
    """Return example IDs, flat images in [0, 1], and labels if supplied."""
    if name not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {name}")
    with np.load(Path(__file__).parent / "fashion_data" / f"{name}.npz") as data:
        features = data["images"].reshape(-1, 784) / 255
        return data["ids"], features, data.get("labels")
