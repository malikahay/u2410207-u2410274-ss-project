"""DSB-SC transmitter and channel model.

    s_k(t) = g_k * x_k(t) * cos(2 pi (f_k + df_k) t + phi_k)
    r(t)   = sum_k s_k(t) + w(t)

Fourier view: cos(2 pi fc t) = (e^{j2pi fc t} + e^{-j2pi fc t}) / 2, so
multiplying by it gives S(f) = [X(f - fc) + X(f + fc)] / 2: the message
spectrum is copied to +/- fc with half amplitude. A 0..B message becomes a
band fc-B .. fc+B (bandwidth 2B). No carrier line is transmitted (suppressed
carrier), which is why the receiver must supply the carrier itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audio_io import quantize_pcm16
from .messages import time_axis


def dsb_sc(x: np.ndarray, fc: float, fs: float, phase: float = 0.0, freq_offset: float = 0.0) -> np.ndarray:
    """DSB-SC modulation. ``phase``/``freq_offset`` model an imperfect transmitter oscillator."""
    return x * np.cos(2 * np.pi * (fc + freq_offset) * time_axis(x.size, fs) + phase)


def awgn_for_band_snr(
    passband_power: float, snr_db: float, band_hz: float, fs: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """White Gaussian noise (flat 0..fs/2) whose power *inside* ``band_hz`` gives the SNR.

    Noise power in a band of width W is sigma^2 * W / (fs/2), so
    sigma^2 = P_signal / SNR * (fs/2) / W.
    """
    sigma2 = passband_power / 10 ** (snr_db / 10) * (fs / 2) / band_hz
    return rng.normal(0.0, np.sqrt(sigma2), n)


@dataclass
class StationSettings:
    fc: float
    gain_db: float = 0.0  # relative transmit level
    phase: float = 0.0  # carrier phase [rad]
    freq_offset: float = 0.0  # carrier frequency error [Hz]


@dataclass
class Transmission:
    mixture: np.ndarray
    fs: int
    messages: dict[str, np.ndarray]  # clean baseband targets (ground truth)
    components: dict[str, np.ndarray]  # each station's modulated signal
    noise: np.ndarray
    stations: dict[str, StationSettings]
    meta: dict = field(default_factory=dict)


def transmit(
    messages: dict[str, np.ndarray],
    stations: dict[str, StationSettings],
    fs: int,
    message_bw: float,
    noise_band_snr_db: float | None = None,
    noise_ref: str = "alpha",
    pcm16: bool = True,
    rng: np.random.Generator | None = None,
) -> Transmission:
    """Build the received mixture.

    noise_band_snr_db : SNR measured inside the reference station's band
        (fc - B .. fc + B), i.e. what a receiver tuned to that station sees.
    pcm16 : pass the mixture through 16-bit quantisation, as happens when it
        is stored as a PCM WAV file (matters for very loud neighbours).
    """
    rng = rng or np.random.default_rng()
    n = next(iter(messages.values())).size
    comps = {}
    for name, x in messages.items():
        st = stations[name]
        comps[name] = 10 ** (st.gain_db / 20) * dsb_sc(x, st.fc, fs, st.phase, st.freq_offset)
    clean = np.sum(list(comps.values()), axis=0)
    if noise_band_snr_db is None:
        noise = np.zeros(n)
    else:
        p_ref = float(np.mean(comps[noise_ref] ** 2))
        noise = awgn_for_band_snr(p_ref, noise_band_snr_db, 2 * message_bw, fs, n, rng)
    mixture = clean + noise
    if pcm16:
        mixture = quantize_pcm16(mixture)
    meta = {
        "fs": fs,
        "message_bw_hz": message_bw,
        "noise_band_snr_db": noise_band_snr_db,
        "noise_ref": noise_ref,
        "pcm16": pcm16,
        "stations": {k: vars(v) for k, v in stations.items()},
    }
    return Transmission(mixture, fs, dict(messages), comps, noise, dict(stations), meta)
