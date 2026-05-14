from __future__ import annotations

import time
from typing import Callable, Dict, List, Tuple

import numpy as np


def normalize_illuminant(L: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(L, dtype=np.float64).reshape(3)
    n = np.linalg.norm(v)
    if n < eps:
        return np.array([1.0, 1.0, 1.0], dtype=np.float64) / np.sqrt(3.0)
    return v / n


def angular_error_deg(L_pred: np.ndarray, L_gt: np.ndarray, eps: float = 1e-12) -> float:
    a = normalize_illuminant(L_pred)
    b = normalize_illuminant(L_gt)
    c = float(np.clip(np.dot(a, b), -1.0 + eps, 1.0 - eps))
    return float(np.degrees(np.arccos(c)))


def trimean(x: np.ndarray) -> float:
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = xs.size
    if n == 0:
        return float("nan")
    q1 = xs[n // 4]
    q3 = xs[(3 * n) // 4]
    return float((q1 + 2 * np.median(xs) + q3) / 4.0)


def summarize_errors(errors_deg: List[float]) -> Dict[str, float]:
    e = np.asarray(errors_deg, dtype=np.float64)
    e_sorted = np.sort(e)
    n = e_sorted.size
    out: Dict[str, float] = {}
    if n == 0:
        for k in ("mean", "median", "trimean", "best25", "worst25"):
            out[k] = float("nan")
        return out
    out["mean"] = float(e.mean())
    out["median"] = float(np.median(e))
    out["trimean"] = trimean(e)
    k25 = max(1, n // 4)
    out["best25"] = float(e_sorted[:k25].mean())
    out["worst25"] = float(e_sorted[-k25:].mean())
    return out


def timed_call(fn: Callable[[], np.ndarray]) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    y = fn()
    dt = time.perf_counter() - t0
    return y, dt
