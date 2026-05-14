from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from awb_lab.utils import color_correction


class AWBMethod(ABC):
    """Unified interface: estimate illuminant in linear RGB, then von Kries correct."""

    name: str = "awb"

    @abstractmethod
    def estimate_illuminant(
        self, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Return L_hat shape (3,) float64, positive; typically L2-normalized."""

    def correct(self, image: np.ndarray, L_hat: np.ndarray) -> np.ndarray:
        return color_correction.apply_white_balance(image, L_hat)
