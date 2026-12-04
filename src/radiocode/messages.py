"""Test-message generator ("Generate" stage, slide 8).

Produces spoken five-digit codes with *known clean targets*, so recovered
audio can be scored objectively. Speech comes from the operating system's
text-to-speech engine (``say`` on macOS). If it is unavailable, a formant-based
pseudo-speech fallback with the same bandwidth and syllabic rhythm is used so
the pipeline and experiments still run anywhere.

Every message is band-limited to 0..B (B = 2 kHz) before modulation, exactly as
in the instructor's files.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
from scipy import signal

from .audio_io import read_wav
from .config import SPEC, SystemSpec
from .filters import FIR, kaiser_lowpass

log = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache" / "speech"
DEFAULT_VOICES = {"alpha": "Samantha", "bravo": "Daniel"}


@dataclass(frozen=True)
class Message:
    code: str  # the five digits, e.g. "47291"
    audio: np.ndarray  # band-limited baseband message, unit RMS, length spec.n_samples
    fs: int
    voice: str
    source: str  # "tts" or "pseudo"


def time_axis(n: int, fs: float) -> np.ndarray:
    return np.arange(n) / fs


def tone(freq: float, n: int, fs: float, amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    return amplitude * np.cos(2 * np.pi * freq * time_axis(n, fs) + phase)


def random_code(rng: np.random.Generator) -> str:
    return "".join(str(d) for d in rng.integers(0, 10, size=5))


def code_to_text(code: str, label: str) -> str:
    digits = ", ".join(code)
    return f"{label} access code. {digits}. I repeat. {digits}."


def tts_available() -> bool:
    return shutil.which("say") is not None


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    g = gcd(fs_in, fs_out)
    return signal.resample_poly(x, fs_out // g, fs_in // g)


def synthesize_tts(text: str, fs: int, voice: str, rate_wpm: int = 160) -> np.ndarray:
    """Text-to-speech through macOS ``say``; cached on disk by (text, voice, rate, fs)."""
    key = hashlib.sha1(f"{text}|{voice}|{rate_wpm}|{fs}".encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"{key}.npy"
    if cache.exists():
        return np.load(cache)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "tts.wav"
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate_wpm), "-o", str(wav),
             "--file-format=WAVE", "--data-format=LEI16@22050", text],
            check=True, capture_output=True,
        )
        x, fs_in = read_wav(wav)
    x = _resample(x, fs_in, fs)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, x)
    return x


# Rough (F1, F2) formant pairs, one per digit, so different digits sound different.
_FORMANTS = {
    "0": (400, 1600), "1": (300, 870), "2": (300, 2200), "3": (500, 1500), "4": (570, 840),
    "5": (700, 1100), "6": (400, 1900), "7": (600, 1700), "8": (660, 1700), "9": (450, 1050),
}


def pseudo_speech(code: str, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Fallback 'speech': glottal pulse train through two formant resonators per digit."""
    f0 = rng.uniform(110, 190)
    pieces = []
    for _ in range(2):
        for d in code:
            n = int(0.35 * fs)
            t = np.arange(n) / fs
            f0_t = f0 * (1 + 0.08 * np.sin(2 * np.pi * 3 * t))  # slight intonation
            phase = 2 * np.pi * np.cumsum(f0_t) / fs
            src = signal.sawtooth(phase)  # harmonic-rich source
            y = src
            for fr in _FORMANTS[d]:
                b, a = signal.iirpeak(fr, Q=6, fs=fs)
                y = signal.lfilter(b, a, y)
            pieces += [y * np.hanning(n), np.zeros(int(0.25 * fs))]
        pieces.append(np.zeros(int(0.8 * fs)))
    return np.concatenate(pieces)


@lru_cache(maxsize=8)
def message_bandlimiter(fs: int, bw: float) -> FIR:
    """Pre-modulation filter: guarantees the message really lives in 0..B."""
    return kaiser_lowpass(0.9 * bw, bw, fs, atten_db=90.0)


def make_message(
    code: str,
    label: str,
    spec: SystemSpec = SPEC,
    voice: str | None = None,
    rng: np.random.Generator | None = None,
    start_s: float = 0.75,
) -> Message:
    """Spoken code placed in a ``spec.duration`` buffer, band-limited, unit RMS."""
    rng = rng or np.random.default_rng(0)
    voice = voice or DEFAULT_VOICES.get(label.lower(), "Samantha")
    if tts_available():
        speech, source = synthesize_tts(code_to_text(code, label.capitalize()), spec.fs, voice), "tts"
    else:
        log.warning("'say' not found: using formant pseudo-speech fallback")
        speech, source = pseudo_speech(code, spec.fs, rng), "pseudo"
    buf = np.zeros(spec.n_samples)
    i0 = int(start_s * spec.fs)
    seg = speech[: max(0, buf.size - i0)]
    buf[i0 : i0 + seg.size] = seg
    buf = message_bandlimiter(spec.fs, spec.message_bw).apply(buf)
    buf /= np.sqrt(np.mean(buf**2))
    return Message(code, buf, spec.fs, voice, source)
