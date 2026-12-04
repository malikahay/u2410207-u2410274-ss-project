"""Linear-phase FIR filters with zero-delay application.

Design choice: windowed-sinc FIR filters with a Kaiser window.

* Linear phase -> every frequency is delayed by the same (N-1)/2 samples, so
  speech is not phase-distorted. We remove that delay exactly when applying the
  filter, so the output lines up sample-for-sample with the input. This matters
  because experiments compare the recovered signal with a known clean target.
* Kaiser's formula gives the number of taps needed for a requested stop-band
  attenuation A [dB] and transition width df:  N ~ (A - 8) / (2.285 * 2 pi df / fs).
  So filter quality is an explicit, tunable design parameter, not a magic number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class FIR:
    taps: np.ndarray
    fs: float
    description: str

    @property
    def numtaps(self) -> int:
        return int(self.taps.size)

    @property
    def delay(self) -> int:
        """Group delay in samples (integer because numtaps is odd)."""
        return (self.taps.size - 1) // 2

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Filter and compensate the linear-phase delay (output aligned with input)."""
        y = signal.fftconvolve(x, self.taps, mode="full")
        return y[self.delay : self.delay + x.size]

    def response(self, n: int = 16384) -> tuple[np.ndarray, np.ndarray]:
        """Frequency [Hz] and magnitude response [dB]."""
        f, h = signal.freqz(self.taps, worN=n, fs=self.fs)
        return f, 20 * np.log10(np.maximum(np.abs(h), 1e-12))

    def enbw(self) -> float:
        """One-sided equivalent noise bandwidth [Hz] of a low-pass with unit DC gain.

        White noise of one-sided PSD N0 comes out with power N0 * ENBW.
        Parseval: sum h^2 = (1/fs) * integral_{-fs/2}^{fs/2} |H(f)|^2 df.
        """
        return float(self.fs * np.sum(self.taps**2) / 2 / np.sum(self.taps) ** 2)


def _kaiser_numtaps(atten_db: float, transition_hz: float, fs: float) -> tuple[int, float]:
    numtaps, beta = signal.kaiserord(atten_db, transition_hz / (fs / 2))
    return numtaps | 1, beta  # force odd -> integer group delay (type-I FIR)


def kaiser_lowpass(f_pass: float, f_stop: float, fs: float, atten_db: float = 80.0) -> FIR:
    """Low-pass: flat to f_pass, at least ``atten_db`` down above f_stop."""
    if not 0 < f_pass < f_stop < fs / 2:
        raise ValueError("need 0 < f_pass < f_stop < fs/2")
    numtaps, beta = _kaiser_numtaps(atten_db, f_stop - f_pass, fs)
    taps = signal.firwin(numtaps, (f_pass + f_stop) / 2, window=("kaiser", beta), fs=fs)
    return FIR(taps, fs, f"Kaiser LPF pass {f_pass:.0f} Hz / stop {f_stop:.0f} Hz / {atten_db:.0f} dB / {numtaps} taps")


def kaiser_bandpass(f_lo: float, f_hi: float, transition_hz: float, fs: float, atten_db: float = 80.0) -> FIR:
    """Band-pass: flat on [f_lo, f_hi], stop-band starts ``transition_hz`` outside."""
    lo_edge = f_lo - transition_hz / 2
    hi_edge = f_hi + transition_hz / 2
    if not 0 < lo_edge < hi_edge < fs / 2:
        raise ValueError("band-pass edges outside (0, fs/2)")
    numtaps, beta = _kaiser_numtaps(atten_db, transition_hz, fs)
    taps = signal.firwin(numtaps, [lo_edge, hi_edge], pass_zero=False, window=("kaiser", beta), fs=fs)
    return FIR(taps, fs, f"Kaiser BPF {f_lo:.0f}-{f_hi:.0f} Hz / {atten_db:.0f} dB / {numtaps} taps")


def naive_lowpass(cutoff: float, fs: float, numtaps: int = 31) -> FIR:
    """Deliberately poor LPF (short, rectangular window: ~21 dB stop-band).

    Used only to demonstrate a failure mode (adjacent-channel leakage).
    """
    taps = signal.firwin(numtaps | 1, cutoff, window="boxcar", fs=fs)
    return FIR(taps, fs, f"naive rectangular-window LPF {cutoff:.0f} Hz / {numtaps | 1} taps")
