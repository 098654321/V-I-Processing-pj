from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def save_heatmap(data: np.ndarray, path: str, title: str = "") -> None:
    plt.figure(figsize=(5, 4))
    plt.imshow(data, aspect="auto", origin="lower")
    plt.colorbar()
    if title:
        plt.title(title)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def save_heatmap_with_gt_bin(
    data: np.ndarray,
    path: str,
    row_center: float,
    col_center: float,
    title: str = "",
) -> None:
    """Mark GT bin center in histogram (row=y, col=x for imshow)."""
    plt.figure(figsize=(5, 4))
    plt.imshow(data, aspect="auto", origin="lower")
    plt.colorbar()
    plt.scatter([col_center], [row_center], c="r", s=40, marker="x", linewidths=2)
    if title:
        plt.title(title)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def save_triptych(
    hists: List[np.ndarray],
    titles: List[str],
    path: str,
) -> None:
    n = len(hists)
    plt.figure(figsize=(4 * n, 3.5))
    for i, (a, t) in enumerate(zip(hists, titles)):
        plt.subplot(1, n, i + 1)
        plt.imshow(a, aspect="auto", origin="lower")
        plt.title(t)
        plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def save_method_grid(
    panels: List[np.ndarray],
    labels: List[str],
    path: str,
    nrow: int = 2,
) -> None:
    """panels: RGB float [0,1] images."""
    ncol = int(np.ceil(len(panels) / nrow))
    plt.figure(figsize=(3 * ncol, 3 * nrow))
    for k, (im, lab) in enumerate(zip(panels, labels)):
        plt.subplot(nrow, ncol, k + 1)
        plt.imshow(np.clip(im, 0, 1))
        plt.title(lab, fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
