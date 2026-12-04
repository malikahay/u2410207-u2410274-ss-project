"""System constants taken from the assignment sheet (slide 11).

Everything that describes *the channel* lives here, so experiments change one
factor by building a modified copy (``dataclasses.replace``) instead of editing
numbers scattered across the code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Channel:
    """One radio station: a name and its (suppressed) carrier frequency."""

    name: str
    fc: float  # carrier frequency [Hz]


ALPHA = Channel("alpha", 6_000.0)
BRAVO = Channel("bravo", 14_000.0)


@dataclass(frozen=True)
class SystemSpec:
    fs: int = 48_000  # samples / s (mono PCM WAV)
    duration: float = 20.0  # s
    message_bw: float = 2_000.0  # each voice occupies 0..B before modulation [Hz]
    channels: tuple[Channel, ...] = (ALPHA, BRAVO)

    @property
    def n_samples(self) -> int:
        return int(round(self.fs * self.duration))

    @property
    def nyquist(self) -> float:
        return self.fs / 2

    def channel(self, name: str) -> Channel:
        for ch in self.channels:
            if ch.name == name:
                return ch
        raise KeyError(f"unknown channel {name!r}; have {[c.name for c in self.channels]}")


SPEC = SystemSpec()
