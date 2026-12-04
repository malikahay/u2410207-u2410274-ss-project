"""Direct DFT implementation and its validation (slide 13).

    X[m] = sum_{n=0}^{N-1} x[n] exp(-j 2 pi m n / N),   f_m = m fs / N

Two implementations are provided on purpose:

* :func:`dft_direct` - the formula typed out as a double loop. It is slow
  (O(N^2) Python operations) but has no hidden tricks: it is the reference.
* :func:`dft_matrix` - the same sum written as a matrix-vector product
  X = W x with W[m, n] = exp(-j 2 pi m n / N). Still O(N^2), but vectorised.

Both are validated against ``numpy.fft.fft`` (an O(N log N) FFT). The rest of
the project uses library FFTs, as the assignment requires.
"""

from __future__ import annotations

import cmath
import time
from dataclasses import asdict, dataclass

import numpy as np


def dft_direct(x) -> np.ndarray:
    """Textbook DFT: explicit double loop over m (frequency) and n (time)."""
    x = [complex(v) for v in np.asarray(x).ravel()]
    N = len(x)
    X = np.empty(N, dtype=complex)
    for m in range(N):
        acc = 0j
        for n in range(N):
            acc += x[n] * cmath.exp(-2j * cmath.pi * m * n / N)
        X[m] = acc
    return X


def dft_matrix(x) -> np.ndarray:
    """DFT as a matrix product X = W x (vectorised, still O(N^2))."""
    x = np.asarray(x, dtype=complex).ravel()
    N = x.size
    n = np.arange(N)
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return W @ x


def idft_matrix(X) -> np.ndarray:
    """Inverse DFT x[n] = (1/N) sum_m X[m] exp(+j 2 pi m n / N)."""
    X = np.asarray(X, dtype=complex).ravel()
    N = X.size
    n = np.arange(N)
    W_inv = np.exp(2j * np.pi * np.outer(n, n) / N)
    return (W_inv @ X) / N


def bin_frequencies(N: int, fs: float) -> np.ndarray:
    """Frequency of every DFT bin, f_m = m fs / N (bins above N/2 are negative freqs)."""
    return np.arange(N) * fs / N


# --------------------------------------------------------------------------- validation


@dataclass
class DFTCheck:
    case: str
    N: int
    max_abs_err_vs_fft: float
    max_abs_err_matrix_vs_direct: float
    roundtrip_err: float
    parseval_rel_err: float
    passed: bool


def _cases(rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    cases: list[tuple[str, np.ndarray]] = []
    for N in (8, 16, 64):
        n = np.arange(N)
        impulse = np.zeros(N)
        impulse[0] = 1.0
        cases += [
            (f"impulse N={N}", impulse),  # X[m] = 1 for all m
            (f"DC N={N}", np.ones(N)),  # X[0] = N, rest 0
            (f"on-bin cosine k=3 N={N}", np.cos(2 * np.pi * 3 * n / N)),  # N/2 at bins 3, N-3
            (f"off-bin cosine k=3.5 N={N}", np.cos(2 * np.pi * 3.5 * n / N)),  # leakage
            (f"random real N={N}", rng.standard_normal(N)),
            (f"random complex N={N}", rng.standard_normal(N) + 1j * rng.standard_normal(N)),
        ]
    # a non power-of-two length (FFT must still agree)
    cases.append(("random real N=100", rng.standard_normal(100)))
    return cases


def validate(seed: int = 0, tol: float = 1e-9) -> list[DFTCheck]:
    """Compare direct DFT with numpy's FFT on short test signals."""
    rng = np.random.default_rng(seed)
    out = []
    for name, x in _cases(rng):
        X_dir = dft_direct(x)
        X_mat = dft_matrix(x)
        X_ref = np.fft.fft(x)
        scale = max(1.0, np.max(np.abs(X_ref)))
        err_fft = float(np.max(np.abs(X_dir - X_ref)) / scale)
        err_mat = float(np.max(np.abs(X_mat - X_dir)) / scale)
        rt = float(np.max(np.abs(idft_matrix(X_dir) - x)))
        # Parseval: sum |x|^2 = (1/N) sum |X|^2
        e_t = float(np.sum(np.abs(x) ** 2))
        e_f = float(np.sum(np.abs(X_dir) ** 2) / len(x))
        pars = abs(e_t - e_f) / max(e_t, 1e-30)
        ok = err_fft < tol and err_mat < tol and rt < tol and pars < tol
        out.append(DFTCheck(name, len(x), err_fft, err_mat, rt, pars, ok))
    return out


def analytic_checks() -> dict[str, bool]:
    """Checks against closed-form answers (not just against another library)."""
    N = 16
    n = np.arange(N)
    res = {}
    X = dft_direct(np.r_[1.0, np.zeros(N - 1)])
    res["impulse -> flat spectrum of ones"] = bool(np.allclose(X, 1.0))
    X = dft_direct(np.ones(N))
    res["DC -> X[0]=N, others 0"] = bool(np.isclose(X[0], N) and np.allclose(X[1:], 0, atol=1e-9))
    X = dft_direct(np.cos(2 * np.pi * 3 * n / N))
    expect = np.zeros(N, complex)
    expect[3] = expect[N - 3] = N / 2
    res["cos(k=3) -> N/2 at bins 3 and N-3"] = bool(np.allclose(X, expect, atol=1e-9))
    X = dft_direct(np.sin(2 * np.pi * 3 * n / N))
    res["sin(k=3) -> phase -90 deg at bin 3"] = bool(np.isclose(np.angle(X[3], deg=True), -90.0))
    X = dft_direct(np.cos(2 * np.pi * 3 * n / N + np.pi / 4))
    res["cos(k=3, +45 deg) -> phase +45 deg at bin 3"] = bool(np.isclose(np.angle(X[3], deg=True), 45.0))
    # time shift by d samples multiplies X[m] by exp(-j 2 pi m d / N)
    rng = np.random.default_rng(1)
    x = rng.standard_normal(N)
    d = 5
    lhs = dft_direct(np.roll(x, d))
    rhs = dft_direct(x) * np.exp(-2j * np.pi * n * d / N)
    res["circular shift theorem"] = bool(np.allclose(lhs, rhs))
    # real input -> conjugate symmetric spectrum
    Xr = dft_direct(x)
    res["real input -> X[N-m] = conj(X[m])"] = bool(np.allclose(Xr[1:][::-1], np.conj(Xr[1:])))
    return res


def timing(lengths=(16, 32, 64, 128, 256, 512), repeats: int = 3) -> list[dict]:
    """Measure runtime of the three implementations (shows O(N^2) vs O(N log N))."""
    rng = np.random.default_rng(0)
    rows = []
    for N in lengths:
        x = rng.standard_normal(N)
        row = {"N": N}
        for label, fn in (("direct_loop", dft_direct), ("matrix", dft_matrix), ("numpy_fft", np.fft.fft)):
            if label == "direct_loop" and N > 512:
                row[label] = float("nan")
                continue
            best = float("inf")
            for _ in range(repeats):
                t0 = time.perf_counter()
                fn(x)
                best = min(best, time.perf_counter() - t0)
            row[label] = best
        rows.append(row)
    return rows


def checks_as_dicts(checks: list[DFTCheck]) -> list[dict]:
    return [asdict(c) for c in checks]
