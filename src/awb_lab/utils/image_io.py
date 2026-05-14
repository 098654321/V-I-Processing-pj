from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


def imread_rgb(path: str | Path) -> np.ndarray:
    """Load image as RGB float32 in [0, 1]. OpenCV is BGR; convert explicitly."""
    p = str(path)
    bgr = cv2.imread(p, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {p}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def resize_if_needed(
    image: np.ndarray, max_long_edge: int, interpolation: int = cv2.INTER_AREA
) -> Tuple[np.ndarray, float]:
    """Resize so long edge <= max_long_edge. Returns (image, scale) where scale is applied edge length ratio."""
    if max_long_edge <= 0:
        return image, 1.0
    h, w = image.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_long_edge:
        return image, 1.0
    scale = max_long_edge / float(long_edge)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    out = cv2.resize(image, (nw, nh), interpolation=interpolation)
    return out.astype(np.float32), scale


def resize_to(image: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """size_hw is (height, width)."""
    h, w = size_hw
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
