"""Radio Access-Code Challenge (Signals and Systems term project, option B).

Signal chain
------------
message x(t) (speech, 0-2 kHz)
    -> DSB-SC modulation  s(t) = x(t) cos(2 pi fc t)
    -> two stations summed (+ optional noise) -> 16-bit PCM WAV @ 48 kHz
    -> receiver: channel band-pass -> multiply by 2 cos(2 pi fc t) -> low-pass
    -> recovered speech (play it, read the five-digit code)
"""

from .config import ALPHA, BRAVO, SPEC, Channel, SystemSpec

__all__ = ["ALPHA", "BRAVO", "SPEC", "Channel", "SystemSpec"]
__version__ = "1.0.0"
