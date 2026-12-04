"""Coherent DSB-SC receiver (slide 10), plus blind carrier recovery.

Baseline path ("known" mode, the assignment's assumption):

    r(t) --[channel BPF fc +/- B]--> y(t) --x 2cos(2 pi fc t)--> v(t) --[LPF B]--> x_hat(t)

Why it works:  y = x cos(wt)  =>  y * 2cos(wt) = x + x cos(2wt).
The LPF keeps the baseband copy x and rejects the copy at 2fc. Every other
station lands at |fc_other - fc| +/- B and is rejected by the LPF as well, as
long as it does not overlap 0..B (carrier spacing >= 2B).

Phase sensitivity: if the transmitter's carrier has phase theta, the output is
x cos(theta): 60 deg halves the amplitude, 90 deg gives *silence*. A frequency
error df gives x cos(2 pi df t + theta): the speech fades in and out.

"blind" mode removes those assumptions (an extension beyond the baseline):

1. Coarse carrier frequency by a *squaring loop*: y^2 = x^2 (1 + cos(2wt+2theta))/2
   contains a spectral line at exactly 2fc (because mean(x^2) > 0) even though
   the DSB-SC signal itself has no carrier line. Peak / 2 = fc.
2. I/Q demodulation at the estimate: I = x cos(theta), Q = x sin(theta).
   Because x is real, the points (I, Q) lie on a line through the origin at
   angle theta. Its direction (principal axis) is estimated per block, the
   doubled angle 2theta is unwrapped and a weighted straight line is fitted,
   which tracks any residual frequency error.
3. x_hat = I cos(theta_hat) + Q sin(theta_hat).
   (A sign ambiguity of 180 deg remains: x and -x sound identical.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .filters import FIR, kaiser_bandpass, kaiser_lowpass, naive_lowpass
from .messages import time_axis


@dataclass(frozen=True)
class ReceiverConfig:
    message_bw: float = 2_000.0  # LPF pass-band edge B [Hz]
    transition_hz: float = 500.0  # LPF/BPF transition width
    stopband_db: float = 80.0  # Kaiser design target
    channel_bandpass: bool = True  # select the station before mixing
    lowpass: Literal["kaiser", "naive"] = "kaiser"
    phase_mode: Literal["known", "blind"] = "known"
    search_hz: float = 50.0  # blind mode: carrier search range around nominal
    block_s: float = 0.25  # blind mode: phase-tracker block length


@dataclass
class CarrierEstimate:
    fc_nominal: float
    fc_hat: float
    theta0: float  # phase at t=0 [rad]
    residual_hz: float  # slope from the phase tracker
    line_to_floor_db: float  # quality of the squaring-loop spectral line


@dataclass
class DemodResult:
    audio: np.ndarray
    fc: float
    stages: dict[str, np.ndarray] = field(default_factory=dict)
    carrier: CarrierEstimate | None = None


class CoherentReceiver:
    def __init__(self, fs: int, config: ReceiverConfig = ReceiverConfig()):
        self.fs = fs
        self.cfg = config
        B, tw = config.message_bw, config.transition_hz
        if config.lowpass == "kaiser":
            self.lpf: FIR = kaiser_lowpass(B, B + tw, fs, config.stopband_db)
        else:
            self.lpf = naive_lowpass(B + tw / 2, fs)
        self._bpf_cache: dict[float, FIR] = {}

    def bandpass(self, fc: float) -> FIR:
        if fc not in self._bpf_cache:
            B = self.cfg.message_bw
            self._bpf_cache[fc] = kaiser_bandpass(fc - B, fc + B, self.cfg.transition_hz, self.fs, self.cfg.stopband_db)
        return self._bpf_cache[fc]

    # ------------------------------------------------------------------ main entry
    def demodulate(self, r: np.ndarray, fc: float, phase: float = 0.0, keep_stages: bool = False) -> DemodResult:
        y = self.bandpass(fc).apply(r) if self.cfg.channel_bandpass else r
        if self.cfg.phase_mode == "known":
            lo = 2 * np.cos(2 * np.pi * fc * time_axis(r.size, self.fs) + phase)
            mixed = y * lo
            x_hat = self.lpf.apply(mixed)
            est = None
        else:
            x_hat, mixed, est = self._blind(y, fc)
        stages = {"received": r, "selected": y, "mixed": mixed, "recovered": x_hat} if keep_stages else {}
        return DemodResult(x_hat, fc, stages, est)

    # ------------------------------------------------------------------ blind mode
    def estimate_carrier_squaring(self, y: np.ndarray, fc_nominal: float) -> tuple[float, float]:
        """Return (fc_hat, line-to-floor ratio in dB) from the 2fc line of y^2.

        Aliasing: squaring doubles every frequency, and 2fc can exceed fs/2.
        Bravo: 2 x 14 kHz = 28 kHz > 24 kHz, so the line appears folded at
        fs - 28 kHz = 20 kHz (and moves *down* when fc moves up). We search at
        the folded position and unfold the result.
        """
        z = y**2
        z = z - z.mean()
        nfft = 1 << int(np.ceil(np.log2(4 * z.size)))  # zero-pad -> fine frequency grid
        Z = np.abs(np.fft.rfft(z * np.hanning(z.size), nfft))
        f = np.fft.rfftfreq(nfft, 1 / self.fs)
        two_fc = 2 * fc_nominal
        folded = two_fc > self.fs / 2
        target = self.fs - two_fc if folded else two_fc
        sel = np.flatnonzero(np.abs(f - target) <= 2 * self.cfg.search_hz)
        if sel.size < 3:
            raise ValueError(f"cannot search for a carrier near {fc_nominal} Hz at fs={self.fs}")
        k = sel[np.argmax(Z[sel])]
        # parabolic interpolation on log magnitude for sub-bin accuracy
        a, b, c = np.log(Z[k - 1 : k + 2] + 1e-300)
        delta = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        f_line = (k + delta) * self.fs / nfft
        if folded:
            f_line = self.fs - f_line
        floor = np.median(Z[sel])
        return f_line / 2, float(20 * np.log10(Z[k] / max(floor, 1e-300)))

    def _blind(self, y: np.ndarray, fc_nominal: float):
        fc_hat, line_db = self.estimate_carrier_squaring(y, fc_nominal)
        t = time_axis(y.size, self.fs)
        w = 2 * np.pi * fc_hat * t
        I = self.lpf.apply(y * 2 * np.cos(w))
        Q = self.lpf.apply(y * -2 * np.sin(w))
        theta = self._track_phase(I, Q)
        x_hat = I * np.cos(theta) + Q * np.sin(theta)
        slope = (theta[-1] - theta[0]) / (t[-1] - t[0]) if t.size > 1 else 0.0
        est = CarrierEstimate(fc_nominal, fc_hat, float(theta[0]), float(slope / (2 * np.pi)), line_db)
        return x_hat, y * 2 * np.cos(w), est

    def _track_phase(self, I: np.ndarray, Q: np.ndarray) -> np.ndarray:
        L = max(1, int(self.cfg.block_s * self.fs))
        nb = I.size // L
        Ib = I[: nb * L].reshape(nb, L)
        Qb = Q[: nb * L].reshape(nb, L)
        sii, sqq, siq = (Ib * Ib).sum(1), (Qb * Qb).sum(1), (Ib * Qb).sum(1)
        psi = np.arctan2(2 * siq, sii - sqq)  # = 2 * theta  (principal-axis angle, mod 2pi)
        weight = np.hypot(sii - sqq, 2 * siq)  # "how line-like" the block is (0 for noise/silence)
        tb = (np.arange(nb) + 0.5) * L / self.fs
        keep = weight > 0.05 * weight.max()
        if keep.sum() < 2:  # too little signal: fall back to one global estimate
            ang = np.arctan2(2 * siq.sum(), sii.sum() - sqq.sum()) / 2
            return np.full(I.size, ang)
        psi_u = np.unwrap(psi[keep])
        coef = np.polyfit(tb[keep], psi_u, 1, w=np.sqrt(weight[keep]))
        t = np.arange(I.size) / self.fs
        return np.polyval(coef, t) / 2
