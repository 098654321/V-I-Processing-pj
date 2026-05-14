from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from awb_lab.base import AWBMethod
from awb_lab.preprocess import create_valid_mask_default, erode_border_mask
from awb_lab.utils import metrics

LuminanceMode = Literal["max_rgb", "luma_bt709"]
WhitePatchVariant = Literal["max", "top0_1", "top1", "top5", "top10"]


def _top_percent_for_variant(variant: WhitePatchVariant) -> float:
    return {"top0_1": 0.1, "top1": 1.0, "top5": 5.0, "top10": 10.0}[variant]


class WhitePatch(AWBMethod):
    name = "white_patch"

    def __init__(
        self,
        variant: WhitePatchVariant = "top1",
        luminance: LuminanceMode = "max_rgb",
        sat_thresh: float = 0.98,
        dark_thresh: float = 0.02,
        aggregation: Literal["mean", "median"] = "mean",
        erode_border_px: int = 0,
        top_percent: Optional[float] = None,
    ):
        self.variant = variant
        self.luminance = luminance
        self.sat_thresh = sat_thresh
        self.dark_thresh = dark_thresh
        self.aggregation = aggregation
        self.erode_border_px = erode_border_px
        self._top_pct_override = top_percent

    def _effective_top_percent(self) -> float:
        if self._top_pct_override is not None:
            return float(self._top_pct_override)
        if self.variant == "max":
            return 1.0
        return _top_percent_for_variant(self.variant)

    def _luminance_map(self, img: np.ndarray) -> np.ndarray:
        if self.luminance == "max_rgb":
            return img.max(axis=2)
        # BT.709 luma on linear RGB
        r, g, b = img[..., 0], img[..., 1], img[..., 2]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    def estimate_illuminant(
        self, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        img = np.clip(image.astype(np.float64), 0.0, 1.0)
        base = create_valid_mask_default(img, self.dark_thresh, self.sat_thresh)
        m = base if mask is None else (base & mask.astype(bool))
        m = erode_border_mask(m, self.erode_border_px)
        if not np.any(m):
            m = np.ones(img.shape[:2], dtype=bool)

        if self.variant == "max":
            sub = img[m]
            L = sub.max(axis=0)
        else:
            pct = self._effective_top_percent()
            Y = self._luminance_map(img)
            flat_r, flat_c = np.where(m)
            Yv = Y[flat_r, flat_c]
            k = max(1, int(np.ceil(Yv.size * (pct / 100.0))))
            order = np.argsort(Yv)[::-1][:k]
            sel_r, sel_c = flat_r[order], flat_c[order]
            sub = img[sel_r, sel_c, :]
            if self.aggregation == "median":
                L = np.median(sub, axis=0)
            else:
                L = sub.mean(axis=0)
        L = np.maximum(L, 1e-12)
        return metrics.normalize_illuminant(L)
