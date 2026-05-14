from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from awb_lab.methods.ffcc import FFCCModel, rgb_to_uv_illuminant, score_from_histogram_fft
from awb_lab.utils import image_io, metrics, viz


def _code_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="results/figures/ffcc_debug")
    ap.add_argument("--gt-r", type=float, default=None, help="GT illuminant R (optional, for hist marker)")
    ap.add_argument("--gt-g", type=float, default=None)
    ap.add_argument("--gt-b", type=float, default=None)
    args = ap.parse_args()

    root = _code_root()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = (root / ckpt).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = FFCCModel.load(str(ckpt))
    img = image_io.imread_rgb(args.image)
    L, corrected, hist, P = model.predict_full(img)

    stem = Path(args.image).stem
    cfg = model.config
    n = cfg.n_bins
    hsz = cfg.bin_size

    if args.gt_r is not None and args.gt_g is not None and args.gt_b is not None:
        Ln = metrics.normalize_illuminant(
            np.array([args.gt_r, args.gt_g, args.gt_b], dtype=np.float64)
        )
        u_gt, v_gt = rgb_to_uv_illuminant(Ln, eps=cfg.eps)
        i_gt = float(np.mod(np.floor((u_gt - cfg.u_lo) / hsz), n))
        j_gt = float(np.mod(np.floor((v_gt - cfg.v_lo) / hsz), n))
        viz.save_heatmap_with_gt_bin(
            hist,
            str(out_dir / f"{stem}_hist_gt.png"),
            i_gt + 0.5,
            j_gt + 0.5,
            title=f"log-chroma hist + GT bin (i={int(i_gt)},j={int(j_gt)})",
        )
    viz.save_heatmap(hist, str(out_dir / f"{stem}_hist.png"), title="log-chroma hist")
    Fnp = model.F.detach().cpu().numpy()
    viz.save_heatmap(Fnp, str(out_dir / f"{stem}_filter.png"), title="F")
    S = score_from_histogram_fft(hist, Fnp, model.config.fft_use_conj)
    viz.save_heatmap(S, str(out_dir / f"{stem}_score.png"), title="score map")
    viz.save_heatmap(P, str(out_dir / f"{stem}_posterior.png"), title="posterior P")
    print("L_hat", L, "wrote figures to", out_dir)


if __name__ == "__main__":
    main()
