"""Audio-error metrics against a known clean target (slide 12).

Primary metric: scale-invariant signal-to-distortion ratio (SI-SDR) [dB]

    s_t = (<x_hat, x> / <x, x>) x          (part of the output explained by the target)
    e   = x_hat - s_t                       (everything else: noise, leakage, distortion)
    SI-SDR = 10 log10(|s_t|^2 / |e|^2)

Scale invariance matters: the receiver's overall gain (and a 180 deg sign flip
from blind phase recovery) do not change intelligibility, so they must not
change the score. 0 dB means the error is as loud as the speech.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

_EPS = 1e-20


def si_sdr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref = np.asarray(reference, float)
    est = np.asarray(estimate, float)
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + _EPS)
    target = alpha * ref
    err = est - target
    return float(10 * np.log10((np.dot(target, target) + _EPS) / (np.dot(err, err) + _EPS)))


def correlation(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Normalised correlation coefficient (sign-insensitive magnitude)."""
    r = np.corrcoef(reference, estimate)[0, 1]
    return float(abs(r))


def power_ratio_db(a: np.ndarray, b: np.ndarray) -> float:
    """10 log10(P_a / P_b)."""
    return float(10 * np.log10((np.mean(np.square(a)) + _EPS) / (np.mean(np.square(b)) + _EPS)))


def band_power(x: np.ndarray, fs: float, f_lo: float, f_hi: float, nperseg: int = 4096) -> float:
    f, p = signal.welch(x, fs, nperseg=nperseg)
    sel = (f >= f_lo) & (f <= f_hi)
    return float(np.trapezoid(p[sel], f[sel]))


def coherent_snr_theory_db(band_snr_db: float, message_bw: float, lpf_enbw: float) -> float:
    """Predicted output SNR of a coherent DSB-SC receiver.

    Narrow-band noise around fc: n = n_c cos(wt) - n_s sin(wt), E[n_c^2] = E[n^2].
    After x 2cos(wt) and the LPF only n_c survives, while the signal power doubles
    (x^2 vs x^2/2). Hence SNR_out = 2 * SNR_band  (+3.01 dB), corrected by the
    ratio of the nominal band B to the LPF's actual noise bandwidth.
    """
    return band_snr_db + 10 * np.log10(2) + 10 * np.log10(message_bw / lpf_enbw)
