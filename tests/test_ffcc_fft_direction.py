import numpy as np

from awb_lab.methods.ffcc import score_from_histogram_fft


def naive_circular_conv2d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2D cyclic convolution (same as scipy.signal.convolve2d ... periodic)."""
    n = a.shape[0]
    out = np.zeros_like(a, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            s = 0.0
            for ii in range(n):
                for jj in range(n):
                    s += float(a[ii, jj]) * float(b[(i - ii) % n, (j - jj) % n])
            out[i, j] = s
    return out


def test_fft_matches_naive_small():
    rng = np.random.default_rng(0)
    for n in (8, 16):
        a = rng.normal(size=(n, n)).astype(np.float64)
        b = rng.normal(size=(n, n)).astype(np.float64)
        ref = naive_circular_conv2d(a, b)
        got = score_from_histogram_fft(a.astype(np.float32), b.astype(np.float32), use_conj=False)
        err = np.abs(ref - got).max()
        assert err < 1e-4, (n, err)


def test_single_peak_shift():
    """Impulse N at (2,3), impulse F at (1,0) -> convolution peak at (3,3)."""
    n = 16
    N = np.zeros((n, n), dtype=np.float64)
    F = np.zeros((n, n), dtype=np.float64)
    N[2, 3] = 1.0
    F[1, 0] = 1.0
    ref = naive_circular_conv2d(N, F)
    ij = np.unravel_index(int(np.argmax(ref)), ref.shape)
    got = score_from_histogram_fft(N.astype(np.float32), F.astype(np.float32), use_conj=False)
    ij2 = np.unravel_index(int(np.argmax(got)), got.shape)
    assert ij == ij2
    assert ij == (3, 3)
