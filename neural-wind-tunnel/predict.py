"""Predict CL and CD with the trained surrogate, without running XFoil."""

import json
from pathlib import Path

import numpy as np
import torch

from model import INPUT_FEATURES, OUTPUT_TARGETS, SurrogateModel

# Relative to this file, so importing from elsewhere works.
HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "surrogate_model.pt"
NORM_STATS_PATH = HERE / "norm_stats.json"

# Training ranges. Inputs outside them get a warning, since the model is extrapolating.
TRAINED_RANGES = {
    "m": (0.0, 0.06),
    "p": (0.2, 0.6),
    "t": (0.06, 0.18),
    "alpha": (-6.0, 14.0),
}

_model = None
_stats = None


def _load():
    """Load the model and stats once."""
    global _model, _stats
    if _model is None:
        _model = SurrogateModel()
        _model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
        _model.eval()
        with open(NORM_STATS_PATH) as f:
            _stats = {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}
    return _model, _stats


def predict(m: float, p: float, t: float, alpha: float) -> dict:
    """Predict CL and CD for one shape and angle (degrees).

    Returns {"cl", "cd", "warnings"}.
    """
    model, stats = _load()

    inputs = {"m": m, "p": p, "t": t, "alpha": alpha}
    warnings = [
        f"{name}={value} is outside the trained range {lo}-{hi}; "
        "prediction is an extrapolation and may be unreliable"
        for name, value in inputs.items()
        for lo, hi in [TRAINED_RANGES[name]]
        if not (lo <= value <= hi)
    ]

    # Must match the normalization used in training.
    x = np.array([[inputs[c] for c in INPUT_FEATURES]], dtype=np.float32)
    x_norm = (x - stats["x_mean"]) / stats["x_std"]

    with torch.no_grad():
        y_norm = model(torch.tensor(x_norm)).numpy()

    y = y_norm * stats["y_std"] + stats["y_mean"]
    result = {name: round(float(y[0, i]), 5) for i, name in enumerate(OUTPUT_TARGETS)}
    result["warnings"] = warnings
    return result


if __name__ == "__main__":
    print("NACA 2412-like shape at 5 deg:", predict(m=0.02, p=0.4, t=0.12, alpha=5))
    print("Symmetric 12% shape at 0 deg: ", predict(m=0.0, p=0.4, t=0.12, alpha=0))
    print("Out-of-range example (t=0.30):", predict(m=0.02, p=0.4, t=0.30, alpha=5))
