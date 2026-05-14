from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

from awb_lab.datasets.base import Sample, read_manifest_csv, train_val_split
from awb_lab.methods.ffcc import (
    FFCCConfig,
    FFCCModel,
    angular_cost_map,
    build_histogram_np,
    gaussian_target_torus,
    preprocess_for_ffcc,
    rgb_to_uv_illuminant,
)
from awb_lab.utils import image_io, metrics


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def ffcc_config_from_raw(raw: dict) -> FFCCConfig:
    return FFCCConfig(
        n_bins=int(raw.get("n_bins", 64)),
        bin_size=float(raw.get("bin_size", 1.0 / 32.0)),
        u_lo=float(raw.get("u_lo", -1.0)),
        v_lo=float(raw.get("v_lo", -1.0)),
        eps=float(raw.get("eps", 1e-6)),
        use_luminance_weight=bool(raw.get("use_luminance_weight", True)),
        sqrt_hist=bool(raw.get("sqrt_hist", True)),
        use_fft=bool(raw.get("use_fft", True)),
        fft_use_conj=bool(raw.get("fft_use_conj", False)),
        dealias_mode=str(raw.get("dealias_mode", "gray_world")),
        preview_size=tuple(raw["preview_size"])
        if raw.get("preview_size")
        else None,
        temperature=float(raw.get("temperature", 1.0)),
        assume_srgb=bool(raw.get("assume_srgb", True)),
        dark_thresh=float(raw.get("dark_thresh", 0.02)),
        sat_thresh=float(raw.get("sat_thresh", 0.98)),
    )


def _batched_softmax(S: torch.Tensor) -> torch.Tensor:
    B = S.shape[0]
    X = S.reshape(B, -1)
    X = X - X.max(dim=1, keepdim=True).values
    P = torch.exp(X)
    P = P / (P.sum(dim=1, keepdim=True) + 1e-12)
    n = int(S.shape[1])
    return P.view(B, n, n)


def auto_center_uv_lo(samples: List[Sample], cfg: FFCCConfig) -> Tuple[float, float]:
    us, vs = [], []
    for s in samples:
        Ln = metrics.normalize_illuminant(s.illuminant)
        u, v = rgb_to_uv_illuminant(Ln, eps=cfg.eps)
        us.append(u)
        vs.append(v)
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)
    period = cfg.period()
    u_center = (u_min + u_max) / 2.0
    v_center = (v_min + v_max) / 2.0
    u_lo = u_center - period / 2.0
    v_lo = v_center - period / 2.0
    return float(u_lo), float(v_lo)


def train_epoch_gaussian_ce(
    model: FFCCModel,
    batch: List[Sample],
    opt: torch.optim.Optimizer,
    tr_cfg: dict,
    device: torch.device,
) -> float:
    cfg = model.config
    n = cfg.n_bins
    h = cfg.bin_size
    sigma = float(tr_cfg.get("target_sigma_bins", 1.5))
    lam = float(tr_cfg.get("lambda_l2", 1e-4))
    hists: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []
    for s in batch:
        img = image_io.imread_rgb(s.image_path)
        img_pre, m = preprocess_for_ffcc(
            img,
            cfg.assume_srgb,
            cfg.dark_thresh,
            cfg.sat_thresh,
            cfg.eps,
            cfg.preview_size,
        )
        hist = build_histogram_np(img_pre, m, cfg)
        Ln = metrics.normalize_illuminant(s.illuminant)
        u_gt, v_gt = rgb_to_uv_illuminant(Ln, eps=cfg.eps)
        i_gt = float(np.mod((u_gt - cfg.u_lo) / h, n))
        j_gt = float(np.mod((v_gt - cfg.v_lo) / h, n))
        T = gaussian_target_torus(i_gt, j_gt, n, sigma)
        hists.append(torch.from_numpy(hist))
        targets.append(torch.from_numpy(T))
    H = torch.stack(hists, dim=0).to(device)
    Tt = torch.stack(targets, dim=0).to(device)
    S = model.forward_score_tensor(H)
    P = _batched_softmax(S)
    loss = -(Tt * torch.log(P + 1e-12)).sum(dim=(-2, -1)).mean()
    loss = loss + lam * (model.F**2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


def train_epoch_angular(
    model: FFCCModel,
    batch: List[Sample],
    opt: torch.optim.Optimizer,
    tr_cfg: dict,
    device: torch.device,
) -> float:
    cfg = model.config
    lam = float(tr_cfg.get("lambda_l2", 1e-4))
    terms: List[torch.Tensor] = []
    for s in batch:
        img = image_io.imread_rgb(s.image_path)
        img_pre, m = preprocess_for_ffcc(
            img,
            cfg.assume_srgb,
            cfg.dark_thresh,
            cfg.sat_thresh,
            cfg.eps,
            cfg.preview_size,
        )
        hist = build_histogram_np(img_pre, m, cfg)
        H = torch.from_numpy(hist).unsqueeze(0).to(device)
        S = model.forward_score_tensor(H)
        P = _batched_softmax(S)[0]
        Ln = metrics.normalize_illuminant(s.illuminant)
        u_gt, v_gt = rgb_to_uv_illuminant(Ln, eps=cfg.eps)
        C = angular_cost_map(u_gt, v_gt, cfg, Ln)
        Ct = torch.from_numpy(C).to(device)
        terms.append((P * Ct).sum())
    opt.zero_grad()
    loss = torch.stack(terms).mean() + lam * (model.F**2).mean()
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


def val_gaussian_ce_mean(model: FFCCModel, val_s: List[Sample], device: torch.device, tr_cfg: dict) -> float:
    if not val_s:
        return float("nan")
    cfg = model.config
    n = cfg.n_bins
    h = cfg.bin_size
    sigma = float(tr_cfg.get("target_sigma_bins", 1.5))
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for s in val_s:
            img = image_io.imread_rgb(s.image_path)
            img_pre, mk = preprocess_for_ffcc(
                img,
                cfg.assume_srgb,
                cfg.dark_thresh,
                cfg.sat_thresh,
                cfg.eps,
                cfg.preview_size,
            )
            hist = build_histogram_np(img_pre, mk, cfg)
            H = torch.from_numpy(hist).unsqueeze(0).to(device)
            Ln = metrics.normalize_illuminant(s.illuminant)
            u_gt, v_gt = rgb_to_uv_illuminant(Ln, eps=cfg.eps)
            i_gt = float(np.mod((u_gt - cfg.u_lo) / h, n))
            j_gt = float(np.mod((v_gt - cfg.v_lo) / h, n))
            T = torch.from_numpy(gaussian_target_torus(i_gt, j_gt, n, sigma)).unsqueeze(0).to(device)
            S = model.forward_score_tensor(H)
            P = _batched_softmax(S)
            ce = -(T * torch.log(P + 1e-12)).sum(dim=(-2, -1)).mean()
            tot += float(ce.cpu())
    model.train()
    return tot / len(val_s)


def val_mean_angular_error_deg(model: FFCCModel, val_s: List[Sample]) -> float:
    if not val_s:
        return float("nan")
    model.eval()
    errs: List[float] = []
    for s in val_s:
        img = image_io.imread_rgb(s.image_path)
        L_hat = model.predict_illuminant(img)
        errs.append(metrics.angular_error_deg(L_hat, s.illuminant))
    model.train()
    return float(np.mean(errs))


def iter_batches(samples: List[Sample], batch_size: int, rng: np.random.Generator):
    idx = np.arange(len(samples))
    rng.shuffle(idx)
    for k in range(0, len(idx), batch_size):
        sel = [samples[int(i)] for i in idx[k : k + batch_size]]
        if sel:
            yield sel


def run_ffcc_training(
    cfg: FFCCConfig,
    train_s: List[Sample],
    val_s: List[Sample],
    out_ckpt: Path,
    train_raw: dict,
    device: torch.device,
    log_csv: Optional[Path] = None,
) -> FFCCModel:
    model = FFCCModel(cfg).to(device)
    nn.init.normal_(model.F, mean=0.0, std=0.01)
    lr = float(train_raw.get("lr", 1e-2))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    epochs = int(train_raw.get("epochs", 200))
    bs = int(train_raw.get("batch_size", 16))
    loss_name = str(train_raw.get("loss", "gaussian_ce"))
    rng = np.random.default_rng(int(train_raw.get("seed", 0)))

    log_f = None
    log_w = None
    if log_csv is not None:
        log_csv.parent.mkdir(parents=True, exist_ok=True)
        log_f = log_csv.open("w", newline="", encoding="utf-8")
        log_w = csv.DictWriter(
            log_f,
            fieldnames=["epoch", "train_loss_mean", "val_ce_mean", "val_mean_ae_deg"],
        )
        log_w.writeheader()

    for ep in range(epochs):
        losses: List[float] = []
        for batch in iter_batches(train_s, bs, rng):
            if loss_name == "angular":
                L = train_epoch_angular(model, batch, opt, train_raw, device)
            else:
                L = train_epoch_gaussian_ce(model, batch, opt, train_raw, device)
            losses.append(L)
        tr_mean = float(np.mean(losses)) if losses else float("nan")
        val_ce = val_gaussian_ce_mean(model, val_s, device, train_raw)
        val_ae = val_mean_angular_error_deg(model, val_s)
        if log_w is not None:
            log_w.writerow(
                {
                    "epoch": ep + 1,
                    "train_loss_mean": tr_mean,
                    "val_ce_mean": val_ce,
                    "val_mean_ae_deg": val_ae,
                }
            )
            log_f.flush()
        if (ep + 1) % max(1, epochs // 10) == 0 or ep == 0:
            print(
                f"epoch {ep+1}/{epochs} train_loss={tr_mean:.5f} val_ce={val_ce:.5f} val_mae_deg={val_ae:.4f}"
            )

    if log_f is not None:
        log_f.close()

    model.save(str(out_ckpt))
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--config", type=str, default="configs/ffcc.yaml")
    ap.add_argument("--out", type=str, default="results/checkpoints/ffcc.pt")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--log-csv",
        type=str,
        default="",
        help="optional path to write per-epoch train/val metrics",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (root / cfg_path).resolve()
    raw = _load_yaml(cfg_path)
    train_raw = raw.get("training", {})
    train_raw.setdefault("seed", args.seed)
    device_s = str(train_raw.get("device", "cpu"))
    device = torch.device(device_s)

    cfg = ffcc_config_from_raw(raw)
    samples = read_manifest_csv(args.manifest)
    rng = np.random.default_rng(args.seed)
    train_s, val_s = train_val_split(samples, val_ratio=args.val_ratio, seed=args.seed)

    if bool(train_raw.get("auto_uv_lo", False)):
        u_lo, v_lo = auto_center_uv_lo(train_s, cfg)
        cfg.u_lo = u_lo
        cfg.v_lo = v_lo

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (root / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    log_p: Optional[Path] = None
    if args.log_csv.strip():
        log_p = Path(args.log_csv.strip())
        if not log_p.is_absolute():
            log_p = (root / log_p).resolve()

    run_ffcc_training(cfg, train_s, val_s, out_path, train_raw, device, log_csv=log_p)
    print("saved", out_path)


if __name__ == "__main__":
    main()
