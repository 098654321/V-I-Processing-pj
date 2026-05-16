#!/usr/bin/env python3
# Build AWB manifest CSV from SimpleCube++ gt.csv (+ optional properties).

from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT / "data" / "raw" / "SimpleCube++"
OUT_DIR = PROJECT_ROOT / "data" / "metadata"


def load_properties(split: str) -> dict[str, str]:
    p = ROOT / "auxiliary" / f"{split}_properties.csv"
    if not p.is_file():
        return {}
    scenes: dict[str, str] = {}
    with p.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            img_id = (row.get("image") or "").strip()
            if not img_id:
                continue
            parts = [
                (row.get("place") or "").strip(),
                (row.get("illumination") or "").strip(),
                (row.get("daytime") or "").strip(),
            ]
            scenes[img_id] = "_".join(x for x in parts if x) or "unknown"
    return scenes


def read_gt_rgb(row: dict[str, str]) -> tuple[float, float, float]:
    if "mean_r" in row and (row.get("mean_r") or "").strip():
        return float(row["mean_r"]), float(row["mean_g"]), float(row["mean_b"])
    if "r" in row and (row.get("r") or "").strip():
        return float(row["r"]), float(row["g"]), float(row["b"])
    keys = list(row.keys())
    raise KeyError(f"No GT columns (mean_r/g/b or r/g/b). Keys: {keys}")


def build_manifest(split: str) -> None:
    split_dir = ROOT / split
    gt_path = split_dir / "gt.csv"
    png_dir = split_dir / "PNG"

    if not gt_path.is_file():
        raise FileNotFoundError(f"Missing gt.csv: {gt_path}")
    if not png_dir.is_dir():
        raise FileNotFoundError(f"Missing PNG dir: {png_dir}")

    scenes = load_properties(split)
    out_csv = OUT_DIR / f"simplecube_{split}.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, object]] = []
    missing_png: list[str] = []

    with gt_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {gt_path}")

        for row in reader:
            img_id = (row.get("image") or "").strip()
            if not img_id:
                continue

            png = png_dir / f"{img_id}.png"
            if not png.is_file():
                missing_png.append(img_id)
                continue

            r, g, b = read_gt_rgb(row)
            rel = Path("..") / "raw" / "SimpleCube++" / split / "PNG" / f"{img_id}.png"
            rows_out.append(
                {
                    "image_path": rel.as_posix(),
                    "r": r,
                    "g": g,
                    "b": b,
                    "scene": scenes.get(img_id, ""),
                }
            )

    if missing_png:
        raise FileNotFoundError(
            f"{split}: {len(missing_png)} PNG missing under {png_dir}. "
            f"Examples: {missing_png[:5]}"
        )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "r", "g", "b", "scene"]
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"[{split}] wrote {len(rows_out)} rows -> {out_csv}")


def main() -> None:
    if not ROOT.is_dir():
        raise SystemExit(f"Dataset not found: {ROOT}")
    for split in ("train", "test"):
        build_manifest(split)
    print("Done.")
    print(f"  train: {OUT_DIR / 'simplecube_train.csv'}")
    print(f"  test:  {OUT_DIR / 'simplecube_test.csv'}")


if __name__ == "__main__":
    main()
