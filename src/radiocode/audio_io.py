"""WAV reading/writing with explicit, documented scaling conventions."""

from __future__ import annotations

import logging
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile

log = logging.getLogger(__name__)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a WAV file as float64 in [-1, 1) and return (samples, fs).

    Integer PCM is scaled by its full-scale value. Multi-channel files are
    averaged to mono with a warning (the assignment specifies mono).
    """
    with warnings.catch_warnings():  # metadata chunks (LIST, FLLR...) are harmless
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        fs, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float64) / 2**31
    elif data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    else:  # float WAV
        x = data.astype(np.float64)
    if x.ndim == 2:
        log.warning("%s has %d channels; averaging to mono", path, x.shape[1])
        x = x.mean(axis=1)
    return x, int(fs)


def to_pcm16(x: np.ndarray, headroom_db: float = 1.0) -> tuple[np.ndarray, float]:
    """Peak-normalise to ``-headroom_db`` dBFS and quantise to int16.

    Returns (int16 samples, gain applied). The gain is returned so callers can
    undo it if they need the original scale.
    """
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    gain = (10 ** (-headroom_db / 20) / peak) if peak > 0 else 1.0
    q = np.clip(np.round(x * gain * 32767), -32768, 32767).astype(np.int16)
    return q, gain


def quantize_pcm16(x: np.ndarray, headroom_db: float = 1.0) -> np.ndarray:
    """What a signal looks like after a round-trip through a 16-bit WAV file
    (returned in the original scale so it can be compared with the input)."""
    q, gain = to_pcm16(x, headroom_db)
    return q.astype(np.float64) / 32767 / gain


def write_wav(path: str | Path, x: np.ndarray, fs: int, headroom_db: float = 1.0) -> Path:
    """Write mono 16-bit PCM, peak-normalised (playback level is irrelevant for codes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    q, _ = to_pcm16(np.asarray(x, dtype=np.float64), headroom_db)
    wavfile.write(str(path), fs, q)
    return path


def play(path: str | Path) -> None:
    """Play a WAV through the system player (afplay on macOS, aplay/ffplay elsewhere)."""
    for cmd in (["afplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
        if shutil.which(cmd[0]):
            subprocess.run([*cmd, str(path)], check=False)
            return
    raise RuntimeError("no audio player found (tried afplay, aplay, ffplay)")
