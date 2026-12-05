"""Unit tests: each one pins down a claim made in the report.

Messages here are band-limited noise (fast, no text-to-speech needed).
"""

from __future__ import annotations

import numpy as np
import pytest

from radiocode import dft
from radiocode.audio_io import quantize_pcm16, read_wav, write_wav
from radiocode.filters import kaiser_bandpass, kaiser_lowpass
from radiocode.messages import message_bandlimiter, tone
from radiocode.metrics import coherent_snr_theory_db, si_sdr_db
from radiocode.receiver import CoherentReceiver, ReceiverConfig
from radiocode.transmitter import StationSettings, dsb_sc, transmit

FS = 48_000
B = 2_000.0
N = 4 * FS  # 4 s is enough for unit tests


def bl_noise(seed: int, n: int = N) -> np.ndarray:
    x = message_bandlimiter(FS, B).apply(np.random.default_rng(seed).standard_normal(n))
    return x / np.sqrt(np.mean(x**2))


def two_station(**kw):
    msgs = {"alpha": bl_noise(1), "bravo": bl_noise(2)}
    st = {"alpha": StationSettings(6000.0, phase=kw.pop("alpha_phase", 0.0), freq_offset=kw.pop("alpha_df", 0.0)),
          "bravo": StationSettings(kw.pop("bravo_fc", 14000.0), kw.pop("bravo_gain_db", 0.0))}
    return transmit(msgs, st, FS, B, rng=np.random.default_rng(0), **kw)


# ----------------------------------------------------------------------------- DFT


def test_direct_dft_matches_fft():
    checks = dft.validate()
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_dft_analytic_properties():
    res = dft.analytic_checks()
    assert all(res.values()), res


@pytest.mark.parametrize("N", [5, 12, 33])
def test_dft_matrix_equals_loop_odd_lengths(N):
    x = np.random.default_rng(N).standard_normal(N)
    np.testing.assert_allclose(dft.dft_matrix(x), dft.dft_direct(x), atol=1e-10)


def test_bin_frequencies():
    f = dft.bin_frequencies(48, 48_000)
    assert f[1] == 1000.0 and f[24] == 24_000.0


# ----------------------------------------------------------------------------- modulation (slide 9)


@pytest.mark.parametrize("ft,fc", [(500.0, 6000.0), (1000.0, 14000.0)])
def test_dsb_sc_tone_moves_to_fc_plus_minus_ft(ft, fc):
    s = dsb_sc(tone(ft, FS, FS), fc, FS)  # 1 s -> 1 Hz bins
    S = np.abs(np.fft.rfft(s)) / FS
    peaks = sorted(np.argsort(S)[-2:])
    assert peaks == [fc - ft, fc + ft]
    np.testing.assert_allclose(S[peaks], 0.25, atol=1e-9)  # (1/2 from cos) x (1/2 one-sided)
    assert S[int(fc)] < 1e-12  # suppressed carrier: no line at fc


def test_band_snr_definition():
    rng = np.random.default_rng(3)
    tx = transmit({"alpha": bl_noise(1)}, {"alpha": StationSettings(6000.0)}, FS, B, noise_band_snr_db=10.0,
                  pcm16=False, rng=rng)
    nb = kaiser_bandpass(4000, 8000, 200, FS).apply(tx.noise)
    snr = 10 * np.log10(np.mean(tx.components["alpha"] ** 2) / np.mean(nb**2))
    assert abs(snr - 10.0) < 0.3


# ----------------------------------------------------------------------------- filters


def test_lowpass_meets_spec():
    lpf = kaiser_lowpass(2000, 2500, FS, 80)
    f, h = lpf.response()
    assert np.max(np.abs(h[f <= 2000])) < 0.01  # pass-band ripple < 0.01 dB
    assert np.max(h[f >= 2500]) < -79.0  # stop-band
    assert lpf.numtaps % 2 == 1


def test_filter_is_zero_delay():
    lpf = kaiser_lowpass(2000, 2500, FS)
    x = tone(300.0, FS, FS)
    y = lpf.apply(x)
    mid = slice(FS // 4, 3 * FS // 4)
    np.testing.assert_allclose(y[mid], x[mid], atol=1e-3)


# ----------------------------------------------------------------------------- receiver


@pytest.mark.parametrize("name,fc", [("alpha", 6000.0), ("bravo", 14000.0)])
def test_baseline_recovery_is_near_perfect(name, fc):
    tx = two_station(pcm16=False)
    y = CoherentReceiver(FS).demodulate(tx.mixture, fc).audio
    # ignore one filter length at each end: a noise "message" starts abruptly at t=0,
    # so the FIR start-up transient is not representative (real speech starts in silence)
    edge = slice(2000, -2000)
    assert si_sdr_db(tx.messages[name][edge], y[edge]) > 80


def test_phase_90_degrees_kills_known_receiver_but_not_blind():
    tx = two_station(alpha_phase=np.pi / 2, noise_band_snr_db=30.0)
    known = CoherentReceiver(FS).demodulate(tx.mixture, 6000.0).audio
    blind = CoherentReceiver(FS, ReceiverConfig(phase_mode="blind")).demodulate(tx.mixture, 6000.0).audio
    assert si_sdr_db(tx.messages["alpha"], known) < 0
    assert si_sdr_db(tx.messages["alpha"], blind) > 30


@pytest.mark.parametrize("name,fc,df", [("alpha", 6000.0, 3.0), ("bravo", 14000.0, 0.0)])
def test_blind_carrier_estimate(name, fc, df):
    """Includes Bravo, whose 2fc line (28 kHz) is aliased to 20 kHz."""
    tx = two_station(alpha_df=df, pcm16=False)
    rx = CoherentReceiver(FS, ReceiverConfig(phase_mode="blind"))
    res = rx.demodulate(tx.mixture, fc)
    assert abs(res.carrier.fc_hat - (fc + df)) < 0.01
    assert si_sdr_db(tx.messages[name], res.audio) > 50


def test_noise_follows_coherent_theory():
    tx = two_station(noise_band_snr_db=10.0, pcm16=False)
    rx = CoherentReceiver(FS)
    got = si_sdr_db(tx.messages["alpha"], rx.demodulate(tx.mixture, 6000.0).audio)
    assert abs(got - coherent_snr_theory_db(10.0, B, rx.lpf.enbw())) < 0.5


def test_overlapping_spectra_cannot_be_separated():
    tx = two_station(bravo_fc=9000.0, pcm16=False)  # spacing 3 kHz < 2B
    y = CoherentReceiver(FS).demodulate(tx.mixture, 6000.0).audio
    assert si_sdr_db(tx.messages["alpha"], y) < 30


# ----------------------------------------------------------------------------- metrics / io


def test_si_sdr_is_scale_and_sign_invariant():
    x = bl_noise(5)
    y = x + 0.01 * bl_noise(6)
    a = si_sdr_db(x, y)
    assert a == pytest.approx(si_sdr_db(x, -3.7 * y), abs=1e-9)
    assert a == pytest.approx(40.0, abs=0.5)


def test_wav_roundtrip(tmp_path):
    x = 0.5 * tone(440.0, 4800, FS)
    p = write_wav(tmp_path / "t.wav", x, FS)
    y, fs = read_wav(p)
    assert fs == FS and y.size == x.size
    assert si_sdr_db(x, y) > 80


def test_quantization_floor_scales_with_neighbour_level():
    """Loud neighbour -> fewer bits for Alpha -> ~1 dB worse per dB of neighbour gain."""
    a = dsb_sc(bl_noise(1), 6000.0, FS)
    b = dsb_sc(bl_noise(2), 14000.0, FS)
    res = []
    for g in (20.0, 40.0):
        mix = a + 10 ** (g / 20) * b
        q = quantize_pcm16(mix) - mix
        rx = CoherentReceiver(FS)
        res.append(10 * np.log10(np.mean(rx.demodulate(a, 6000.0).audio ** 2)
                                 / np.mean(rx.demodulate(q, 6000.0).audio ** 2)))
    assert res[0] - res[1] == pytest.approx(20.0, abs=1.5)
