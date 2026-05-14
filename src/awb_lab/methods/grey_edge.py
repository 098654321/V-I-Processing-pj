from __future__ import annotations

from typing import Optional, Union

import cv2
import numpy as np

from awb_lab.base import AWBMethod
from awb_lab.utils import color_correction, metrics

INF = float("inf")


def preprocess_image(image: np.ndarray, assume_srgb: bool = False) -> np.ndarray:
    """Input RGB image -> float32 linear RGB [0,1]."""
    x = image
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    x = np.clip(x.astype(np.float32), 0.0, 1.0)
    if assume_srgb:
        x = np.power(x, 2.2, dtype=np.float32)
    return x


def create_valid_mask(
    image: np.ndarray,
    dark_thresh: float = 0.02,
    sat_thresh: float = 0.98,
    mask_dark: bool = True,
    mask_saturated: bool = True,
) -> np.ndarray:
    rgb = np.clip(image.astype(np.float32), 0.0, 1.0)
    lum = rgb.mean(axis=2)
    m = np.ones(rgb.shape[:2], dtype=bool)
    if mask_dark:
        m &= lum > dark_thresh
    if mask_saturated:
        m &= (rgb[..., 0] < sat_thresh) & (rgb[..., 1] < sat_thresh) & (rgb[..., 2] < sat_thresh)
    return m


def _erode_mask(mask: np.ndarray, erode_border_px: int) -> np.ndarray:
    if erode_border_px <= 0:
        return mask
    h, w = mask.shape[:2]
    out = mask.copy()
    k = erode_border_px
    out[:k, :] = False
    out[-k:, :] = False
    out[:, :k] = False
    out[:, -k:] = False
    return out


def estimate_illuminant_grey_edge(
    image: np.ndarray,
    order: int = 1,
    minkowski_p: Union[float, int] = 6,
    sigma: float = 1.0,
    mask: Optional[np.ndarray] = None,
    eps: float = 1e-6,
    mask_dark: bool = True,
    mask_saturated: bool = True,
    dark_thresh: float = 0.02,
    sat_thresh: float = 0.98,
    erode_border_px: int = 5,
) -> np.ndarray:
    img = np.clip(image.astype(np.float32), 0.0, 1.0)
    if mask is None:
        m = create_valid_mask(
            img,
            dark_thresh=dark_thresh,
            sat_thresh=sat_thresh,
            mask_dark=mask_dark,
            mask_saturated=mask_saturated,
        )
    else:
        m = mask.astype(bool)
    m = _erode_mask(m, erode_border_px)
    if not np.any(m):
        m = np.ones(img.shape[:2], dtype=bool)

    h, w = img.shape[:2]
    values = []
    p = float(minkowski_p)
    use_inf = np.isinf(p)

    for c in range(3):
        ch = img[:, :, c]
        if sigma > 0:
            ksize = max(3, int(2 * round(3 * sigma) + 1))
            ch_s = cv2.GaussianBlur(ch, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        else:
            ch_s = ch

        if order == 0:
            resp = np.abs(ch_s)
        elif order == 1:
            dx = cv2.Sobel(ch_s, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(ch_s, cv2.CV_32F, 0, 1, ksize=3)
            resp = np.sqrt(dx * dx + dy * dy)
        else:
            raise ValueError("order must be 0 or 1")

        rv = resp[m]
        if rv.size == 0:
            values.append(eps)
            continue
        if use_inf:
            val = float(np.max(rv))
        else:
            val = float((np.mean(np.power(rv.astype(np.float64), p))) ** (1.0 / p)))
        values.append(val)

    L = np.maximum(np.asarray(values, dtype=np.float64), eps)
    n = np.linalg.norm(L)
    if n < eps:
        return np.array([1.0, 1.0, 1.0], dtype=np.float64) / np.sqrt(3.0)
    return L / n


def apply_white_balance(image: np.ndarray, illuminant: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return color_correction.apply_white_balance(image, illuminant, eps=eps)


class GreyEdge(AWBMethod):
    name = "grey_edge"

    def __init__(
        self,
        order: int = 1,
        minkowski_p: float = 6.0,
        sigma: float = 1.0,
        mask_dark: bool = True,
        mask_saturated: bool = True,
        dark_thresh: float = 0.02,
        sat_thresh: float = 0.98,
        erode_border_px: int = 5,
        eps: float = 1e-6,
    ):
        self.order = order
        self.minkowski_p = minkowski_p
        self.sigma = sigma
        self.mask_dark = mask_dark
        self.mask_saturated = mask_saturated
        self.dark_thresh = dark_thresh
        self.sat_thresh = sat_thresh
        self.erode_border_px = erode_border_px
        self.eps = eps

    def estimate_illuminant(
        self, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        L = estimate_illuminant_grey_edge(
            image,
            order=self.order,
            minkowski_p=self.minkowski_p,
            sigma=self.sigma,
            mask=mask,
            eps=self.eps,
            mask_dark=self.mask_dark,
            mask_saturated=self.mask_saturated,
            dark_thresh=self.dark_thresh,
            sat_thresh=self.sat_thresh,
            erode_border_px=self.erode_border_px,
        )
        return metrics.normalize_illuminant(L)
