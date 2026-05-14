from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

from awb_lab.datasets.base import read_manifest_csv
from awb_lab.methods.gray_world import GrayWorld
from awb_lab.methods.grey_edge import GreyEdge
from awb_lab.methods.white_patch import WhitePatch
from awb_lab.preprocess import preprocess_for_methods
from awb_lab.utils import image_io, metrics


def _code_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_visual_compare(root: Path, args: argparse.Namespace) -> None:
    """Experiment 4 style: input + each method (gamma display) + optional GT WB."""
    from awb_lab.evaluate import build_methods
    from awb_lab.utils.color_correction import apply_white_balance, linear_to_srgb_display
    from awb_lab.utils import viz

    ypath = Path(args.visual_yaml)
    if not ypath.is_absolute():
        ypath = (root / ypath).resolve()
    vcfg = _load_yaml(ypath)
    yaml_dir = ypath.parent

    m_rel = vcfg.get("methods_config", args.methods_config)
    mpath = Path(m_rel)
    if not mpath.is_absolute():
        mpath = (root / mpath).resolve()
    mcfg = _load_yaml(mpath)

    gw_cfg = mcfg.get("gray_world", {})
    ffcc_ckpt = (args.ffcc_checkpoint or vcfg.get("ffcc_checkpoint", "") or "").strip()
    if ffcc_ckpt and not Path(ffcc_ckpt).is_absolute():
        ffcc_ckpt = str((root / ffcc_ckpt).resolve())

    methods = build_methods(mcfg, ffcc_ckpt if ffcc_ckpt else None)

    gt_map: Dict[str, np.ndarray] = {}
    man = (vcfg.get("manifest") or "").strip()
    if man:
        manp = Path(man)
        if not manp.is_absolute():
            manp = (yaml_dir / manp).resolve()
        for s in read_manifest_csv(str(manp)):
            gt_map[str(Path(s.image_path).resolve())] = metrics.normalize_illuminant(
                s.illuminant
            )

    images = vcfg.get("images") or []
    if not images:
        raise SystemExit("visual YAML: 'images' list is required")

    out_rel = vcfg.get("out_dir", "results/figures/visual_compare")
    out_dir = Path(out_rel)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    assume_srgb = bool(mcfg.get("assume_srgb", True))
    dark_t = float(mcfg.get("dark_thresh", 0.02))
    sat_t = float(mcfg.get("sat_thresh", 0.98))

    for entry in images:
        ip = entry if isinstance(entry, str) else entry.get("path", "")
        if not str(ip).strip():
            continue
        img_p = Path(str(ip).strip())
        if not img_p.is_absolute():
            img_p = (yaml_dir / img_p).resolve()
        img0 = image_io.imread_rgb(img_p)
        linear, mask = preprocess_for_methods(
            img0,
            assume_srgb=assume_srgb,
            dark_thresh=dark_t,
            sat_thresh=sat_t,
            high_saturation=bool(gw_cfg.get("mask_high_saturation", False)),
            sat_ratio_thresh=float(gw_cfg.get("sat_ratio_thresh", 0.95)),
        )
        key = str(img_p.resolve())
        L_gt = gt_map.get(key)

        panels: List[np.ndarray] = [linear_to_srgb_display(linear)]
        labels: List[str] = ["input"]

        for name, mth in methods:
            if name == "ffcc":
                L_hat = mth.estimate_illuminant(img0, mask=None)
            else:
                L_hat = mth.estimate_illuminant(linear, mask=mask)
            corr = apply_white_balance(linear, L_hat)
            panels.append(linear_to_srgb_display(corr))
            lr, lg, lb = float(L_hat[0]), float(L_hat[1]), float(L_hat[2])
            lab = f"{name}\nest L=[{lr:.3f},{lg:.3f},{lb:.3f}]"
            if L_gt is not None:
                ae = metrics.angular_error_deg(L_hat, L_gt)
                lab += f"\nAE={ae:.2f} deg"
            labels.append(lab)

        if L_gt is not None:
            panels.append(linear_to_srgb_display(apply_white_balance(linear, L_gt)))
            labels.append("GT WB")

        ncol = min(3, len(panels))
        nrow = int(np.ceil(len(panels) / ncol))
        viz.save_method_grid(
            panels, labels, str(out_dir / f"{img_p.stem}_compare.png"), nrow=nrow
        )
    print("wrote figures under", out_dir)


def run_ffcc_bins_sweep(root: Path, args: argparse.Namespace) -> None:
    """Train FFCC with n_bins in {32,64,128}; write checkpoints and sweep summary CSV."""
    import torch

    from awb_lab.train_ffcc import (
        auto_center_uv_lo,
        ffcc_config_from_raw,
        run_ffcc_training,
        train_val_split,
        val_mean_angular_error_deg,
    )

    fpath = Path(args.ffcc_config.strip())
    if not fpath.is_absolute():
        fpath = (root / fpath).resolve()
    raw = _load_yaml(fpath)
    train_raw = raw.get("training", {})
    train_raw["seed"] = int(args.seed)
    device = torch.device(str(train_raw.get("device", "cpu")))

    mtrain = Path(args.manifest_train.strip())
    if not mtrain.is_absolute():
        mtrain = (root / mtrain).resolve()
    train_all = read_manifest_csv(str(mtrain))
    if not train_all:
        raise SystemExit("empty manifest_train")

    val_m = args.manifest_val.strip()
    if val_m:
        mv = Path(val_m)
        if not mv.is_absolute():
            mv = (root / mv).resolve()
        train_s = list(train_all)
        val_s = read_manifest_csv(str(mv))
        if not val_s:
            raise SystemExit("empty manifest_val")
    else:
        train_s, val_s = train_val_split(
            train_all,
            val_ratio=float(args.val_ratio),
            seed=int(args.seed),
        )

    out_dir = Path(args.out_dir.strip())
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep_rows: List[Dict[str, object]] = []
    for n in (32, 64, 128):
        raw_n = deepcopy(raw)
        raw_n["n_bins"] = int(n)
        cfg = ffcc_config_from_raw(raw_n)
        if bool(train_raw.get("auto_uv_lo", False)):
            u_lo, v_lo = auto_center_uv_lo(train_s, cfg)
            cfg.u_lo = u_lo
            cfg.v_lo = v_lo
        ckpt = out_dir / f"ffcc_n{n}.pt"
        log_csv = out_dir / f"ffcc_n{n}_train_log.csv"
        model = run_ffcc_training(
            cfg, train_s, val_s, ckpt, train_raw, device, log_csv=log_csv
        )
        mae = val_mean_angular_error_deg(model, val_s)
        sweep_rows.append(
            {
                "n_bins": n,
                "val_mean_ae_deg": mae,
                "checkpoint": str(ckpt),
                "train_log_csv": str(log_csv),
            }
        )

    sweep_csv = out_dir / "ffcc_n_bins_sweep.csv"
    with sweep_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)
    print("wrote", sweep_csv)


def eval_variant(
    samples, mcfg: dict, variant_name: str, factory
) -> Tuple[Dict[str, float], float]:
    assume_srgb = bool(mcfg.get("assume_srgb", True))
    gw_cfg = mcfg.get("gray_world", {})
    errs: List[float] = []
    times: List[float] = []
    for s in samples:
        img0 = image_io.imread_rgb(s.image_path)
        linear, mask = preprocess_for_methods(
            img0,
            assume_srgb=assume_srgb,
            dark_thresh=float(mcfg.get("dark_thresh", 0.02)),
            sat_thresh=float(mcfg.get("sat_thresh", 0.98)),
            high_saturation=bool(gw_cfg.get("mask_high_saturation", False)),
            sat_ratio_thresh=float(gw_cfg.get("sat_ratio_thresh", 0.95)),
        )
        mth = factory()
        L_gt = metrics.normalize_illuminant(s.illuminant)

        def _est():
            return mth.estimate_illuminant(linear, mask=mask)

        L_hat, dt = metrics.timed_call(_est)
        errs.append(metrics.angular_error_deg(L_hat, L_gt))
        times.append(dt)
    sm = metrics.summarize_errors(errs)
    sm["mean_time_sec"] = float(np.mean(times)) if times else float("nan")
    sm["variant"] = variant_name
    return sm, float(np.mean(times))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        type=str,
        default="sweep",
        choices=("sweep", "visual", "ffcc_bins"),
        help="sweep: param tables; visual: YAML grids; ffcc_bins: train 32/64/128 histograms",
    )
    ap.add_argument("--manifest", type=str, default="", help="required for sweep")
    ap.add_argument("--methods-config", type=str, default="configs/methods.yaml")
    ap.add_argument("--out", type=str, default="results/tables/param_sweep.csv")
    ap.add_argument(
        "--visual-yaml",
        type=str,
        default="",
        help="for mode=visual: YAML listing images and optional manifest for GT",
    )
    ap.add_argument(
        "--ffcc-checkpoint",
        type=str,
        default="",
        help="for mode=visual: override checkpoint path (else read from YAML)",
    )
    ap.add_argument(
        "--manifest-train",
        type=str,
        default="",
        help="for mode=ffcc_bins: training manifest CSV",
    )
    ap.add_argument(
        "--manifest-val",
        type=str,
        default="",
        help="for mode=ffcc_bins: optional val manifest (else split from train)",
    )
    ap.add_argument(
        "--ffcc-config",
        type=str,
        default="configs/ffcc.yaml",
        help="for mode=ffcc_bins: FFCC yaml",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="results/ffcc_bins_sweep",
        help="for mode=ffcc_bins: output directory for checkpoints and sweep CSV",
    )
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = _code_root()
    if args.mode == "ffcc_bins":
        if not args.manifest_train.strip():
            raise SystemExit("mode=ffcc_bins requires --manifest-train")
        run_ffcc_bins_sweep(root, args)
        return

    if args.mode == "visual":
        if not args.visual_yaml.strip():
            raise SystemExit("mode=visual requires --visual-yaml")
        run_visual_compare(root, args)
        return

    if not args.manifest.strip():
        raise SystemExit("mode=sweep requires --manifest")

    man_path = Path(args.manifest.strip())
    if not man_path.is_absolute():
        man_path = (root / man_path).resolve()

    mpath = Path(args.methods_config)
    if not mpath.is_absolute():
        mpath = (root / mpath).resolve()
    base_cfg = _load_yaml(mpath)
    samples = read_manifest_csv(str(man_path))
    if not samples:
        raise SystemExit("empty manifest")

    rows: List[Dict[str, object]] = []

    for use_mask in (True, False):
        name = f"gray_world_mask={use_mask}"

        def _gw_factory(um=use_mask):
            return GrayWorld(
                use_mask=um,
                dark_thresh=float(base_cfg.get("dark_thresh", 0.02)),
                sat_thresh=float(base_cfg.get("sat_thresh", 0.98)),
            )

        sm, _ = eval_variant(samples, base_cfg, name, _gw_factory)
        rows.append(dict(method="gray_world", **sm))

    for variant in ("max", "top0_1", "top1", "top5", "top10"):
        name = f"white_patch_{variant}"

        def _wp_factory(v=variant):
            return WhitePatch(
                variant=v,
                luminance=str(base_cfg.get("white_patch", {}).get("luminance", "max_rgb")),
                sat_thresh=float(base_cfg.get("sat_thresh", 0.98)),
                dark_thresh=float(base_cfg.get("dark_thresh", 0.02)),
            )

        sm, _ = eval_variant(samples, base_cfg, name, _wp_factory)
        rows.append(dict(method="white_patch", **sm))

    ge_base = deepcopy(base_cfg.get("grey_edge", {}))
    for sigma in (0.0, 1.0, 2.0):
        name = f"grey_edge_sigma={sigma}"

        def _ge_factory(sig=sigma):
            cfg = deepcopy(ge_base)
            return GreyEdge(
                order=int(cfg.get("order", 1)),
                minkowski_p=float(cfg.get("minkowski_p", 6.0)),
                sigma=float(sig),
                mask_dark=bool(cfg.get("mask_dark", True)),
                mask_saturated=bool(cfg.get("mask_saturated", True)),
                dark_thresh=float(base_cfg.get("dark_thresh", 0.02)),
                sat_thresh=float(base_cfg.get("sat_thresh", 0.98)),
                erode_border_px=int(cfg.get("erode_border_px", 5)),
            )

        sm, _ = eval_variant(samples, base_cfg, name, _ge_factory)
        rows.append(dict(method="grey_edge", **sm))

    sigma_fix = float(ge_base.get("sigma", 1.0))
    for order in (0, 1):
        for p in (1.0, 2.0, 4.0, 6.0, 8.0):
            name = f"grey_edge_order={order}_p={p}_sigma={sigma_fix}"

            def _ge_p_factory(o=order, mp=p, sig=sigma_fix):
                cfg = deepcopy(ge_base)
                return GreyEdge(
                    order=int(o),
                    minkowski_p=float(mp),
                    sigma=float(sig),
                    mask_dark=bool(cfg.get("mask_dark", True)),
                    mask_saturated=bool(cfg.get("mask_saturated", True)),
                    dark_thresh=float(base_cfg.get("dark_thresh", 0.02)),
                    sat_thresh=float(base_cfg.get("sat_thresh", 0.98)),
                    erode_border_px=int(cfg.get("erode_border_px", 5)),
                )

            sm, _ = eval_variant(samples, base_cfg, name, _ge_p_factory)
            rows.append(dict(method="grey_edge", **sm))

    for order in (0, 1):
        name = f"grey_edge_order={order}_p=inf_sigma={sigma_fix}"

        def _ge_inf_factory(o=order, sig=sigma_fix):
            cfg = deepcopy(ge_base)
            return GreyEdge(
                order=int(o),
                minkowski_p=float("inf"),
                sigma=float(sig),
                mask_dark=bool(cfg.get("mask_dark", True)),
                mask_saturated=bool(cfg.get("mask_saturated", True)),
                dark_thresh=float(base_cfg.get("dark_thresh", 0.02)),
                sat_thresh=float(base_cfg.get("sat_thresh", 0.98)),
                erode_border_px=int(cfg.get("erode_border_px", 5)),
            )

        sm, _ = eval_variant(samples, base_cfg, name, _ge_inf_factory)
        rows.append(dict(method="grey_edge", **sm))

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (root / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
