from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from awb_lab.utils import metrics


def linearize_srgb_approx(image: np.ndarray, assume_srgb: bool) -> np.ndarray:
    """If assume_srgb, apply gamma 2.2 to approximate linear RGB."""
    x = np.clip(image.astype(np.float32), 0.0, 1.0)
    if assume_srgb:
        return np.power(x, 2.2, dtype=np.float32)
    return x


def create_valid_mask_default(
    image: np.ndarray,
    dark_thresh: float = 0.02,
    sat_thresh: float = 0.98,
    high_saturation: bool = False,
    sat_ratio_thresh: float = 0.95,
) -> np.ndarray:
    """
    Valid pixels: luminance above dark_thresh, no channel above sat_thresh.
    Optional high_saturation filter drops pixels where max(rgb)/sum(rgb) is large (dominant channel).
    """
    rgb = np.clip(image.astype(np.float32), 0.0, 1.0)
    lum = rgb.mean(axis=2)
    m = (lum > dark_thresh) & (rgb[..., 0] < sat_thresh) & (rgb[..., 1] < sat_thresh) & (rgb[..., 2] < sat_thresh)
    if high_saturation:
        s = rgb.sum(axis=2) + 1e-8
        mx = rgb.max(axis=2)
        ratio = mx / s
        m = m & (ratio < sat_ratio_thresh)
    return m.astype(bool)


def erode_border_mask(mask: np.ndarray, erode_px: int) -> np.ndarray:
    if erode_px <= 0:
        return mask
    h, w = mask.shape[:2]
    out = mask.copy()
    out[:erode_px, :] = False
    out[-erode_px:, :] = False
    out[:, :erode_px] = False
    out[:, -erode_px:] = False
    return out


def preprocess_for_methods(
    image_rgb_u8_or_f32: np.ndarray,
    assume_srgb: bool,
    dark_thresh: float = 0.02,
    sat_thresh: float = 0.98,
    high_saturation: bool = False,
    sat_ratio_thresh: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (linear_rgb float32 [0,1], valid_mask bool)."""
    x = image_rgb_u8_or_f32
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    x = np.clip(x.astype(np.float32), 0.0, 1.0)
    linear = linearize_srgb_approx(x, assume_srgb)
    mask = create_valid_mask_default(
        linear, dark_thresh, sat_thresh, high_saturation, sat_ratio_thresh
    )
    return linear, mask


def synthetic_flat_lit_image(L_gt: np.ndarray, level: float = 0.5) -> np.ndarray:
    """Constant scene lit by L_gt: image = level * (L / mean(L)) for neutral-ish mid gray."""
    L = np.asarray(L_gt, dtype=np.float64).reshape(3)
    L = np.maximum(L, 1e-8)
    rgb = level * (L / L.mean())
    rgb = np.clip(rgb, 0.0, 1.0)
    h, w = 48, 64
    return np.tile(rgb.reshape(1, 1, 3), (h, w, 1)).astype(np.float32)


def synthetic_sanity_gray_world() -> float:
    """Return max angular error (deg) for Gray World on flat lit scene (should be ~0)."""
    from awb_lab.methods.gray_world import GrayWorld

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(5):
        L = rng.random(3).astype(np.float64) + 0.1
        img = synthetic_flat_lit_image(L)
        gw = GrayWorld(use_mask=False)
        L_hat = gw.estimate_illuminant(img, mask=None)
        err = metrics.angular_error_deg(L_hat, L)
        worst = max(worst, err)
    return float(worst)


if __name__ == "__main__":
    e = synthetic_sanity_gray_world()
    print("synthetic_sanity_gray_world max_error_deg (5 trials):", e)
