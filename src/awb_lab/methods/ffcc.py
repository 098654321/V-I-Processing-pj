from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from awb_lab.base import AWBMethod

from awb_lab.preprocess import linearize_srgb_approx
from awb_lab.utils import color_correction, metrics
from awb_lab.utils import image_io as image_io_mod


@dataclass
class FFCCConfig:
    n_bins: int = 64
    bin_size: float = 1.0 / 32.0
    u_lo: float = -1.0
    v_lo: float = -1.0
    eps: float = 1e-6
    use_luminance_weight: bool = True
    sqrt_hist: bool = True
    use_fft: bool = True
    fft_use_conj: bool = False
    dealias_mode: Literal["gray_world", "none"] = "gray_world"
    preview_size: Optional[Tuple[int, int]] = (64, 48)  # (H, W)
    temperature: float = 1.0
    assume_srgb: bool = True
    dark_thresh: float = 0.02
    sat_thresh: float = 0.98

    def period(self) -> float:
        return float(self.n_bins * self.bin_size)


def rgb_to_uv_illuminant(L: np.ndarray, eps: float = 1e-6) -> Tuple[float, float]:
    L = np.maximum(np.asarray(L, dtype=np.float64).reshape(3), eps)
    return float(np.log((L[1] + eps) / (L[0] + eps))), float(np.log((L[1] + eps) / (L[2] + eps)))


def uv_to_rgb_illuminant(u: float, v: float, eps: float = 1e-12) -> np.ndarray:
    r = float(np.exp(-u))
    g = 1.0
    b = float(np.exp(-v))
    L = np.array([r, g, b], dtype=np.float64)
    L = np.maximum(L, eps)
    return metrics.normalize_illuminant(L)


def angular_error(L_pred: np.ndarray, L_gt: np.ndarray) -> float:
    return metrics.angular_error_deg(L_pred, L_gt)


def preprocess_for_ffcc(
    image_rgb: np.ndarray,
    assume_srgb: bool,
    dark_thresh: float,
    sat_thresh: float,
    eps: float,
    preview_size: Optional[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    x = image_rgb
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    x = np.clip(x.astype(np.float32), 0.0, 1.0)
    x = linearize_srgb_approx(x, assume_srgb)
    if preview_size is not None:
        x = image_io_mod.resize_to(x, preview_size)
    rgb_min = x.min(axis=2)
    m = (rgb_min > eps) & ((x.sum(axis=2)) > dark_thresh) & (x.max(axis=2) < sat_thresh)
    return x, m


def build_histogram_np(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    cfg: FFCCConfig,
) -> np.ndarray:
    """Return histogram (n,n) float32, L1-normalized; optional sqrt and re-norm."""
    n = cfg.n_bins
    h = cfg.bin_size
    eps = cfg.eps
    img = np.clip(image.astype(np.float64), 0.0, 1.0)
    if mask is None:
        m = np.ones(img.shape[:2], dtype=bool)
    else:
        m = mask.astype(bool)
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    u = np.log((G + eps) / (R + eps))
    v = np.log((G + eps) / (B + eps))
    i = (np.floor((u - cfg.u_lo) / h).astype(np.int64) % n)
    j = (np.floor((v - cfg.v_lo) / h).astype(np.int64) % n)
    wts = np.ones_like(R)
    if cfg.use_luminance_weight:
        wts = np.sqrt(R * R + G * G + B * B)
    H = np.zeros((n, n), dtype=np.float64)
    mi, mj = np.where(m)
    np.add.at(H, (i[mi, mj], j[mi, mj]), wts[mi, mj])
    s = H.sum() + eps
    H = H / s
    if cfg.sqrt_hist:
        H = np.sqrt(np.maximum(H, 0.0))
        H = H / (H.sum() + eps)
    return H.astype(np.float32)


def circular_mean_2d(
    P: np.ndarray, u_lo: float, v_lo: float, h: float, n: int
) -> Tuple[float, float]:
    assert P.shape == (n, n)
    p_i = P.sum(axis=1)
    p_j = P.sum(axis=0)
    theta = 2.0 * np.pi * np.arange(n, dtype=np.float64) / n
    xi = float(np.sum(p_i * np.cos(theta)))
    yi = float(np.sum(p_i * np.sin(theta)))
    xj = float(np.sum(p_j * np.cos(theta)))
    yj = float(np.sum(p_j * np.sin(theta)))
    mu_i = (np.arctan2(yi, xi) * n / (2.0 * np.pi)) % n
    mu_j = (np.arctan2(yj, xj) * n / (2.0 * np.pi)) % n
    u_hat = u_lo + h * float(mu_i)
    v_hat = v_lo + h * float(mu_j)
    return u_hat, v_hat


def gray_world_dealias(
    u_hat: float,
    v_hat: float,
    image: np.ndarray,
    mask: Optional[np.ndarray],
    n: int,
    h: float,
    eps: float,
) -> Tuple[float, float]:
    img = np.clip(image.astype(np.float64), 0.0, 1.0)
    if mask is None:
        m = np.ones(img.shape[:2], dtype=bool)
    else:
        m = mask.astype(bool)
    if not np.any(m):
        m = np.ones(img.shape[:2], dtype=bool)
    R = img[..., 0][m].sum()
    G = img[..., 1][m].sum()
    B = img[..., 2][m].sum()
    u_bar = float(np.log((G + eps) / (R + eps)))
    v_bar = float(np.log((G + eps) / (B + eps)))
    period = n * h
    u_final = u_hat - period * np.floor((u_hat - u_bar) / period + 0.5)
    v_final = v_hat - period * np.floor((v_hat - v_bar) / period + 0.5)
    return float(u_final), float(v_final)


def score_from_histogram_fft(
    hist: np.ndarray, F: np.ndarray, use_conj: bool
) -> np.ndarray:
    """hist, F shape (n,n) real. Returns real score map same shape."""
    N = torch.from_numpy(hist.astype(np.float64))
    W = torch.from_numpy(F.astype(np.float64))
    FN = torch.fft.fft2(N)
    FW = torch.fft.fft2(W)
    if use_conj:
        S = torch.fft.ifft2(FN * torch.conj(FW))
    else:
        S = torch.fft.ifft2(FN * FW)
    return S.real.numpy().astype(np.float64)


def softmax_2d(S: np.ndarray, temperature: float = 1.0, eps: float = 1e-12) -> np.ndarray:
    X = (S / max(temperature, eps)).astype(np.float64)
    X = X - X.max()
    P = np.exp(X)
    P /= P.sum() + eps
    return P.astype(np.float64)


class FFCCModel(nn.Module):
    def __init__(self, config: FFCCConfig):
        super().__init__()
        self.config = config
        self.F = nn.Parameter(torch.zeros(config.n_bins, config.n_bins))

    def build_histogram(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        return build_histogram_np(image, mask, self.config)

    def forward_score_tensor(self, hist_b: torch.Tensor) -> torch.Tensor:
        """hist_b: (B,n,n)"""
        cfg = self.config
        Fw = self.F
        if hist_b.dim() == 2:
            hist_b = hist_b.unsqueeze(0)
        FN = torch.fft.fft2(hist_b.double())
        FW = torch.fft.fft2(Fw.double().unsqueeze(0).expand(hist_b.shape[0], -1, -1))
        if cfg.fft_use_conj:
            S = torch.fft.ifft2(FN * torch.conj(FW))
        else:
            S = torch.fft.ifft2(FN * FW)
        return S.real.float()

    def predict_uv(
        self,
        image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        use_circular_mean: bool = True,
    ) -> Tuple[float, float, np.ndarray]:
        cfg = self.config
        img, m = preprocess_for_ffcc(
            image,
            cfg.assume_srgb,
            cfg.dark_thresh,
            cfg.sat_thresh,
            cfg.eps,
            cfg.preview_size,
        )
        if mask is not None:
            if mask.shape[:2] != img.shape[:2]:
                raise ValueError("mask spatial shape must match preprocessed image")
            m = m & mask.astype(bool)
        hist = self.build_histogram(img, m)
        Fnp = self.F.detach().cpu().numpy()
        if cfg.use_fft:
            S = score_from_histogram_fft(hist, Fnp, cfg.fft_use_conj)
        else:
            # fallback naive circular conv (slow, for debugging)
            raise NotImplementedError("use_fft=False not implemented")
        P = softmax_2d(S, cfg.temperature)
        n = cfg.n_bins
        if use_circular_mean:
            u_hat, v_hat = circular_mean_2d(P, cfg.u_lo, cfg.v_lo, cfg.bin_size, n)
        else:
            ij = np.argmax(P)
            i0, j0 = divmod(ij, n)
            u_hat = cfg.u_lo + cfg.bin_size * float(i0)
            v_hat = cfg.v_lo + cfg.bin_size * float(j0)
        if cfg.dealias_mode == "gray_world":
            u_f, v_f = gray_world_dealias(u_hat, v_hat, img, m, n, cfg.bin_size, cfg.eps)
        else:
            u_f, v_f = u_hat, v_hat
        return u_f, v_f, P

    def predict_illuminant(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        u, v, _ = self.predict_uv(image, mask=mask, use_circular_mean=True)
        return uv_to_rgb_illuminant(u, v, eps=self.config.eps)

    def correct(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        L = self.predict_illuminant(image, mask=mask)
        img_lin, _ = preprocess_for_ffcc(
            image,
            self.config.assume_srgb,
            self.config.dark_thresh,
            self.config.sat_thresh,
            self.config.eps,
            preview_size=None,
        )
        return color_correction.apply_white_balance(img_lin, L, eps=self.config.eps)

    def predict_full(
        self, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns L_hat, corrected_linear, histogram, posterior P."""
        cfg = self.config
        img, m = preprocess_for_ffcc(
            image,
            cfg.assume_srgb,
            cfg.dark_thresh,
            cfg.sat_thresh,
            cfg.eps,
            cfg.preview_size,
        )
        if mask is not None:
            m = m & mask.astype(bool)
        hist = self.build_histogram(img, m)
        Fnp = self.F.detach().cpu().numpy()
        S = score_from_histogram_fft(hist, Fnp, cfg.fft_use_conj)
        P = softmax_2d(S, cfg.temperature)
        u_hat, v_hat = circular_mean_2d(P, cfg.u_lo, cfg.v_lo, cfg.bin_size, cfg.n_bins)
        if cfg.dealias_mode == "gray_world":
            u_f, v_f = gray_world_dealias(
                u_hat, v_hat, img, m, cfg.n_bins, cfg.bin_size, cfg.eps
            )
        else:
            u_f, v_f = u_hat, v_hat
        L = uv_to_rgb_illuminant(u_f, v_f, eps=cfg.eps)
        img_full, _ = preprocess_for_ffcc(
            image,
            cfg.assume_srgb,
            cfg.dark_thresh,
            cfg.sat_thresh,
            cfg.eps,
            preview_size=None,
        )
        corrected = color_correction.apply_white_balance(img_full, L, eps=cfg.eps)
        return L.astype(np.float64), corrected, hist, P

    def save(self, path: str) -> None:
        payload: Dict[str, Any] = {"config": asdict(self.config), "F": self.F.detach().cpu().numpy()}
        torch.save(payload, path)

    @staticmethod
    def load(path: str, map_location: str = "cpu") -> "FFCCModel":
        try:
            payload = torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=map_location)
        cfg = FFCCConfig(**payload["config"])
        m = FFCCModel(cfg)
        m.F.data = torch.as_tensor(payload["F"], dtype=torch.float32, device=m.F.device)
        return m


class FFCCAWB(AWBMethod):
    """Thin AWBMethod wrapper around a trained FFCCModel."""

    name = "ffcc"

    def __init__(self, model: FFCCModel):
        self.model = model

    @staticmethod
    def from_checkpoint(path: str, map_location: str = "cpu") -> "FFCCAWB":
        return FFCCAWB(FFCCModel.load(path, map_location=map_location))

    def estimate_illuminant(
        self, image: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        return self.model.predict_illuminant(image, mask=mask)


def angular_cost_map(
    u_gt: float,
    v_gt: float,
    cfg: FFCCConfig,
    L_gt: np.ndarray,
) -> np.ndarray:
    """Per-bin angular error in radians, shape (n,n), with torus-wrapped aliases."""
    n = cfg.n_bins
    h = cfg.bin_size
    period = cfg.period()
    Lgt = metrics.normalize_illuminant(L_gt)
    C = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            u_ij = cfg.u_lo + h * i
            v_ij = cfg.v_lo + h * j
            u_ij = u_ij - period * float(np.round((u_ij - u_gt) / period))
            v_ij = v_ij - period * float(np.round((v_ij - v_gt) / period))
            Lij = uv_to_rgb_illuminant(float(u_ij), float(v_ij), eps=cfg.eps)
            C[i, j] = metrics.angular_error_deg(Lij, Lgt) * (np.pi / 180.0)
    return C


def gaussian_target_torus(
    i_gt: float, j_gt: float, n: int, sigma_bins: float, eps: float = 1e-12
) -> np.ndarray:
    """2D Gaussian on torus grid, normalized."""
    ii = np.arange(n, dtype=np.float64)[:, None]
    jj = np.arange(n, dtype=np.float64)[None, :]
    di = np.minimum(np.abs(ii - i_gt), n - np.abs(ii - i_gt))
    dj = np.minimum(np.abs(jj - j_gt), n - np.abs(jj - j_gt))
    d2 = di * di + dj * dj
    T = np.exp(-d2 / (2.0 * sigma_bins * sigma_bins))
    T /= T.sum() + eps
    return T.astype(np.float64)
