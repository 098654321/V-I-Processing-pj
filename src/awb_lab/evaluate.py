from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from awb_lab.base import AWBMethod
from awb_lab.datasets.base import read_manifest_csv
from awb_lab.methods.ffcc import FFCCAWB, FFCCModel
from awb_lab.methods.gray_world import GrayWorld
from awb_lab.methods.grey_edge import GreyEdge
from awb_lab.methods.white_patch import WhitePatch
from awb_lab.preprocess import preprocess_for_methods
from awb_lab.utils import color_correction, image_io, metrics


def _code_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_methods(
    mcfg: dict, ffcc_ckpt: Optional[str]
) -> List[Tuple[str, AWBMethod]]:
    gw_cfg = mcfg.get("gray_world", {})
    gw = GrayWorld(
        use_mask=bool(gw_cfg.get("use_mask", True)),
        dark_thresh=float(mcfg.get("dark_thresh", 0.02)),
        sat_thresh=float(mcfg.get("sat_thresh", 0.98)),
        mask_high_saturation=bool(gw_cfg.get("mask_high_saturation", False)),
        sat_ratio_thresh=float(gw_cfg.get("sat_ratio_thresh", 0.95)),
        erode_border_px=int(gw_cfg.get("erode_border_px", 0)),
    )

    wp = WhitePatch(
        variant=str(mcfg.get("white_patch", {}).get("variant", "top1")),
        luminance=str(mcfg.get("white_patch", {}).get("luminance", "max_rgb")),
        sat_thresh=float(mcfg.get("sat_thresh", 0.98)),
        dark_thresh=float(mcfg.get("dark_thresh", 0.02)),
        aggregation=str(mcfg.get("white_patch", {}).get("aggregation", "mean")),
        erode_border_px=int(mcfg.get("white_patch", {}).get("erode_border_px", 0)),
    )

    ge_cfg = mcfg.get("grey_edge", {})
    ge = GreyEdge(
        order=int(ge_cfg.get("order", 1)),
        minkowski_p=float(ge_cfg.get("minkowski_p", 6.0)),
        sigma=float(ge_cfg.get("sigma", 1.0)),
        mask_dark=bool(ge_cfg.get("mask_dark", True)),
        mask_saturated=bool(ge_cfg.get("mask_saturated", True)),
        dark_thresh=float(mcfg.get("dark_thresh", 0.02)),
        sat_thresh=float(mcfg.get("sat_thresh", 0.98)),
        erode_border_px=int(ge_cfg.get("erode_border_px", 5)),
    )

    out: List[Tuple[str, AWBMethod]] = [
        ("gray_world", gw),
        ("white_patch", wp),
        ("grey_edge", ge),
    ]

    if ffcc_ckpt and Path(ffcc_ckpt).is_file():
        ff = FFCCAWB.from_checkpoint(ffcc_ckpt)
        out.append(("ffcc", ff))
    else:
        print("warning: FFCC checkpoint missing; skipping ffcc in evaluation.")
    return out


def _union_fieldnames(rowdicts: List[Dict[str, object]]) -> List[str]:
    keys: List[str] = []
    seen: set[str] = set()
    for row in rowdicts:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def _ffcc_meta_from_ckpt(path: str) -> Dict[str, object]:
    try:
        m = FFCCModel.load(path)
        n = int(m.config.n_bins)
        return {"ffcc_n_bins": n, "ffcc_num_params": int(m.F.numel()), "ffcc_preview_hw": m.config.preview_size}
    except Exception:
        return {"ffcc_n_bins": "", "ffcc_num_params": "", "ffcc_preview_hw": ""}


def _maybe_ref_mse(
    linear: np.ndarray,
    corrected: np.ndarray,
    ref_path: Optional[Path],
    assume_srgb: bool,
) -> Optional[float]:
    if ref_path is None or not ref_path.is_file():
        return None
    ref = image_io.imread_rgb(ref_path)
    if ref.shape[:2] != linear.shape[:2]:
        ref = cv2.resize(ref, (linear.shape[1], linear.shape[0]), interpolation=cv2.INTER_AREA)
    ref = np.clip(ref.astype(np.float32), 0.0, 1.0)
    ref_lin = ref
    if assume_srgb:
        ref_lin = np.power(ref, 2.2, dtype=np.float32)
    mse = float(np.mean((corrected.astype(np.float64) - ref_lin.astype(np.float64)) ** 2))
    return mse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--methods-config", type=str, default="configs/methods.yaml")
    ap.add_argument("--ffcc-checkpoint", type=str, default="")
    ap.add_argument("--out", type=str, default="results/tables/metrics.csv")
    ap.add_argument(
        "--group-by-scene",
        action="store_true",
        help="if manifest has scene column, write metrics_by_scene.csv",
    )
    args = ap.parse_args()

    root = _code_root()
    mpath = Path(args.methods_config)
    if not mpath.is_absolute():
        mpath = (root / mpath).resolve()
    mcfg = _load_yaml(mpath)

    ffcc_ckpt = args.ffcc_checkpoint.strip()
    if ffcc_ckpt and not Path(ffcc_ckpt).is_absolute():
        ffcc_ckpt = str((root / ffcc_ckpt).resolve())

    methods = build_methods(mcfg, ffcc_ckpt if ffcc_ckpt else None)

    man_path = Path(args.manifest.strip())
    if not man_path.is_absolute():
        man_path = (root / man_path).resolve()
    samples = read_manifest_csv(str(man_path))
    if not samples:
        raise SystemExit("empty manifest")
    assume_srgb = bool(mcfg.get("assume_srgb", True))
    max_long_edge = int(mcfg.get("max_long_edge", 0))
    gw_cfg = mcfg.get("gray_world", {})
    high_sat = bool(gw_cfg.get("mask_high_saturation", False))
    sat_ratio = float(gw_cfg.get("sat_ratio_thresh", 0.95))

    rows: List[Dict[str, object]] = []
    per_method_errors: Dict[str, List[float]] = {n: [] for n, _ in methods}
    per_method_time: Dict[str, List[float]] = {n: [] for n, _ in methods}
    scene_method_errors: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for s in samples:
        img0 = image_io.imread_rgb(s.image_path)
        if max_long_edge > 0:
            img0, _ = image_io.resize_if_needed(img0, max_long_edge)
        h0, w0 = int(img0.shape[0]), int(img0.shape[1])
        linear, mask = preprocess_for_methods(
            img0,
            assume_srgb=assume_srgb,
            dark_thresh=float(mcfg.get("dark_thresh", 0.02)),
            sat_thresh=float(mcfg.get("sat_thresh", 0.98)),
            high_saturation=high_sat,
            sat_ratio_thresh=sat_ratio,
        )
        L_gt = metrics.normalize_illuminant(s.illuminant)
        scene = (s.scene_tag or "").strip() or "unknown"
        for name, mth in methods:
            if name == "ffcc":

                def _est(m=mth, im=img0):
                    return m.estimate_illuminant(im, mask=None)

            else:

                def _est(m=mth, lin=linear, mk=mask):
                    return m.estimate_illuminant(lin, mask=mk)

            L_hat, dt = metrics.timed_call(_est)
            ae = metrics.angular_error_deg(L_hat, L_gt)
            per_method_errors[name].append(ae)
            per_method_time[name].append(dt)
            corr = color_correction.apply_white_balance(linear, L_hat)
            ref_mse = _maybe_ref_mse(linear, corr, s.wb_ref_path, assume_srgb)
            row: Dict[str, object] = {
                "image_path": str(s.image_path),
                "scene": scene,
                "height": h0,
                "width": w0,
                "method": name,
                "angular_error_deg": ae,
                "time_sec": dt,
                "L_hat_r": float(L_hat[0]),
                "L_hat_g": float(L_hat[1]),
                "L_hat_b": float(L_hat[2]),
            }
            if ref_mse is not None:
                row["wb_ref_mse"] = ref_mse
            rows.append(row)
            scene_method_errors[scene][name].append(ae)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (root / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _union_fieldnames(rows)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if rows:
            w.writeheader()
            w.writerows(rows)

    summary_path = out_path.with_name(out_path.stem + "_summary.csv")
    sum_rows = []
    ffcc_meta = _ffcc_meta_from_ckpt(ffcc_ckpt) if ffcc_ckpt and Path(ffcc_ckpt).is_file() else {}
    for name, _ in methods:
        e = per_method_errors[name]
        t = per_method_time[name]
        sm = metrics.summarize_errors(e)
        rec = {
            "method": name,
            "mean_deg": sm["mean"],
            "median_deg": sm["median"],
            "trimean_deg": sm["trimean"],
            "best25_deg": sm["best25"],
            "worst25_deg": sm["worst25"],
            "mean_time_sec": float(np.mean(t)) if t else float("nan"),
        }
        if name == "ffcc" and ffcc_meta:
            rec.update({k: v for k, v in ffcc_meta.items() if k.startswith("ffcc_")})
        sum_rows.append(rec)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_union_fieldnames(sum_rows))
        if sum_rows:
            w.writeheader()
            w.writerows(sum_rows)

    if args.group_by_scene:
        scene_path = out_path.with_name(out_path.stem + "_by_scene.csv")
        srows: List[Dict[str, object]] = []
        for scene, md in sorted(scene_method_errors.items()):
            for method_name, errs in md.items():
                sm = metrics.summarize_errors(errs)
                srows.append(
                    {
                        "scene": scene,
                        "method": method_name,
                        "n": len(errs),
                        "mean_deg": sm["mean"],
                        "median_deg": sm["median"],
                        "trimean_deg": sm["trimean"],
                        "best25_deg": sm["best25"],
                        "worst25_deg": sm["worst25"],
                    }
                )
        if srows:
            with scene_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=_union_fieldnames(srows))
                w.writeheader()
                w.writerows(srows)
            print("wrote", scene_path)

    print("wrote", out_path)
    print("wrote", summary_path)


if __name__ == "__main__":
    main()
