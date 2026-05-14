from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Sample:
    image_path: Path
    illuminant: np.ndarray  # shape (3,) float
    scene_tag: Optional[str] = None
    wb_ref_path: Optional[Path] = None  # optional WB-corrected reference image (linear or sRGB per README)


def read_manifest_csv(path: str | Path) -> List[Sample]:
    """CSV columns: image_path,r,g,b[,scene][,wb_ref_path optional]. Paths relative to CSV dir."""
    p = Path(path).expanduser().resolve()
    root = p.parent
    rows: List[Sample] = []
    with p.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("Empty CSV")
        for raw in reader:
            d = {k.strip(): v for k, v in raw.items()}
            ip = d["image_path"].strip()
            img_p = Path(ip)
            if not img_p.is_absolute():
                img_p = (root / img_p).resolve()
            L = np.array(
                [float(d["r"]), float(d["g"]), float(d["b"])], dtype=np.float64
            )
            tag = d.get("scene", d.get("tag"))
            wb_ref = (d.get("wb_ref_path") or d.get("reference_wb_path") or "").strip()
            wb_p: Optional[Path] = None
            if wb_ref:
                wb_p = Path(wb_ref)
                if not wb_p.is_absolute():
                    wb_p = (root / wb_p).resolve()
                else:
                    wb_p = wb_p.resolve()
            rows.append(
                Sample(image_path=img_p, illuminant=L, scene_tag=tag, wb_ref_path=wb_p)
            )
    return rows


def train_val_split(
    samples: Sequence[Sample], val_ratio: float = 0.1, seed: int = 0
) -> Tuple[List[Sample], List[Sample]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(samples))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(samples) * val_ratio))) if len(samples) > 2 else 1
    val_idx = set(idx[:n_val].tolist())
    train = [samples[i] for i in range(len(samples)) if i not in val_idx]
    val = [samples[i] for i in range(len(samples)) if i in val_idx]
    if not train:
        train, val = val, train
    return train, val
