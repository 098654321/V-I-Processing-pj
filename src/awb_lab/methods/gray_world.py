from __future__ import annotations

from typing import Optional

import numpy as np

from awb_lab.base import AWBMethod
from awb_lab.preprocess import create_valid_mask_default, erode_border_mask
from awb_lab.utils import metrics


class GrayWorld(AWBMethod):
    """Illuminant ~ channel means (Gray World). L_hat proportional to mu_R, mu_G, mu_B."""

    name = "gray_world"

    def __init__(
        self,
        use_mask: bool = True,
        dark_thresh: float = 0.02,
        sat_thresh: float = 0.98,
        mask_high_saturation: bool = False,
        sat_ratio_thresh: float = 0.95,
        erode_border_px: int = 0,
    ):
        self.use_mask = use_mask
        self.dark_thresh = dark_thresh
        self.sat_thresh = sat_thresh
        self.mask_high_saturation = mask_high_saturation
        self.sat_ratio_thresh = sat_ratio_thresh
        self.erode_border_px = erode_border_px

    def estimate_illuminant(
        self, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        img = np.clip(image.astype(np.float64), 0.0, 1.0)
        if self.use_mask:
            if mask is None:
                m = create_valid_mask_default(
                    img,
                    self.dark_thresh,
                    self.sat_thresh,
                    self.mask_high_saturation,
                    self.sat_ratio_thresh,
                )
            else:
                m = mask.astype(bool)
            m = erode_border_mask(m, self.erode_border_px)
            if not np.any(m):
                m = np.ones(img.shape[:2], dtype=bool)
            mu = img[m].mean(axis=0)
        else:
            mu = img.reshape(-1, 3).mean(axis=0)
        L = np.maximum(mu, 1e-12)
        return metrics.normalize_illuminant(L)
