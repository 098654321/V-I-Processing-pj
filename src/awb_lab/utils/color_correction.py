from __future__ import annotations

import numpy as np


def apply_white_balance(
    image: np.ndarray, illuminant: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """von Kries diagonal correction: gain = mean(L)/L, clip to [0,1]."""
    L = np.asarray(illuminant, dtype=np.float64).reshape(3)
    L = np.maximum(L, eps)
    gain = float(L.mean()) / L
    out = image.astype(np.float64) * gain.reshape(1, 1, 3)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def linear_to_srgb_display(linear: np.ndarray, gamma: float = 1.0 / 2.2) -> np.ndarray:
    """Simple gamma for visualization only."""
    return np.clip(linear.astype(np.float64) ** gamma, 0.0, 1.0).astype(np.float32)
