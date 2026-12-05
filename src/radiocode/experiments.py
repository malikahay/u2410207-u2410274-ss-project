"""Controlled experiments (slides 12 and 14).

Protocol (identical for every experiment)
-----------------------------------------
* ONE factor changes; everything else stays at the baseline of slide 11.
* >= 3 settings (we use 5-9) and 3 trials per setting.
* A *trial* is a fixed pair of spoken messages (different codes and voices per
  trial). The same three message pairs are reused at every setting, so the
  comparison between settings is paired: differences come from the factor,
  not from the speech content. Noise realisations are seeded per
  (experiment, setting, trial), so every number is exactly reproducible.
* Score: SI-SDR of the recovered Alpha (or Bravo) speech vs. its clean target.

Each experiment carries its written prediction, made before running it.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .audio_io import write_wav
from .config import SPEC
from .messages import Message, make_message, random_code
from .metrics import coherent_snr_theory_db, correlation, power_ratio_db, si_sdr_db
from .receiver import CoherentReceiver, ReceiverConfig
from .transmitter import StationSettings, transmit

log = logging.getLogger(__name__)

N_TRIALS = 3
TRIAL_VOICES = [("Samantha", "Daniel"), ("Karen", "Fred"), ("Daniel", "Samantha")]
BASE_RX = ReceiverConfig()


def trial_messages(trial: int) -> dict[str, Message]:
    rng = np.random.default_rng(1000 + trial)
    va, vb = TRIAL_VOICES[trial % len(TRIAL_VOICES)]
    return {
        "alpha": make_message(random_code(rng), "alpha", SPEC, va, rng),
        "bravo": make_message(random_code(rng), "bravo", SPEC, vb, rng),
    }


@dataclass
class TrialOutput:
    rows: list[dict]
    audio: dict[str, np.ndarray] = field(default_factory=dict)  # example audio for listening


@dataclass
class Experiment:
    key: str
    lead: str
    factor: str
    question: str
    prediction: str
    settings: list
    x_key: str
    x_label: str
    run_trial: Callable[[float, int, dict[str, Message], np.random.Generator], TrialOutput]
    plot_kwargs: dict = field(default_factory=dict)


def _score(row_base: dict, series: str, est: np.ndarray, msgs: dict[str, Message], target: str, **extra) -> dict:
    return {
        **row_base,
        "series": series,
        "si_sdr_db": si_sdr_db(msgs[target].audio, est),
        "corr": correlation(msgs[target].audio, est),
        **extra,
    }


def _sir_db(rx: CoherentReceiver, tx, fc: float, wanted: str, unwanted: str) -> float:
    """Signal-to-interference ratio at the receiver output, measured by superposition.

    The receiver is linear, so feeding each station's signal through it *separately*
    shows exactly how much of the unwanted station reaches the output.
    """
    return power_ratio_db(rx.demodulate(tx.components[wanted], fc).audio,
                          rx.demodulate(tx.components[unwanted], fc).audio)


def _stations(alpha_fc=6000.0, bravo_fc=14000.0, bravo_gain_db=0.0, alpha_phase=0.0, alpha_df=0.0):
    return {
        "alpha": StationSettings(alpha_fc, 0.0, alpha_phase, alpha_df),
        "bravo": StationSettings(bravo_fc, bravo_gain_db),
    }


def _audios(msgs):
    return {k: m.audio for k, m in msgs.items()}


# ============================================================================ E1


def _run_carrier_sep(sep_khz, trial, msgs, rng) -> TrialOutput:
    fb = 6000.0 + 1000.0 * sep_khz
    tx = transmit(_audios(msgs), _stations(bravo_fc=fb), SPEC.fs, SPEC.message_bw, rng=rng)
    rx = CoherentReceiver(SPEC.fs, BASE_RX)
    base = {"sep_khz": sep_khz, "trial": trial, "bravo_fc": fb}
    ya = rx.demodulate(tx.mixture, 6000.0).audio
    yb = rx.demodulate(tx.mixture, fb).audio
    rows = [_score(base, "Alpha output (fc = 6 kHz)", ya, msgs, "alpha",
                   sir_db=_sir_db(rx, tx, 6000.0, "alpha", "bravo")),
            _score(base, "Bravo output (fc = 6 kHz + Δ)", yb, msgs, "bravo",
                   sir_db=_sir_db(rx, tx, fb, "bravo", "alpha"))]
    return TrialOutput(rows, {"alpha_out": ya, "mixture": tx.mixture})


E1 = Experiment(
    key="e1_carrier_separation",
    lead="Rixsitillaeva Lobar",
    factor="Carrier separation Δ = f_Bravo − f_Alpha (Alpha fixed at 6 kHz)",
    question="When do the channels become hard to separate?",
    prediction=(
        "Each station occupies fc ± B (B = 2 kHz), so the spectra touch when Δ = 2B = 4 kHz. "
        "After mixing with 2cos(2π·6k·t), Bravo lands at Δ ± B; it stays outside the LPF "
        "(pass 2.0 kHz, stop 2.5 kHz) while Δ − B ≥ 2.5 kHz, i.e. Δ ≥ 4.5 kHz. Prediction: "
        "a flat plateau limited only by the filters for Δ ≥ 4.5 kHz, a gradual drop between "
        "4.5 and 4 kHz (only the filter's transition band is hit), and a steep collapse below "
        "4 kHz because the spectra overlap and NO linear filter can separate overlapping spectra. "
        "Because speech energy is concentrated below ~1 kHz, the collapse is predicted to become "
        "severe only once Bravo's strong low-frequency part (fc_B − 1 kHz) enters Alpha's band, "
        "around Δ ≈ 3 kHz."
    ),
    settings=[8.0, 6.0, 5.0, 4.5, 4.25, 4.0, 3.5, 3.0, 2.5, 2.0],
    x_key="sep_khz",
    x_label="Carrier separation Δ (kHz)",
    run_trial=_run_carrier_sep,
    plot_kwargs=dict(invert_x=True, vlines=[(4.5, "Δ = 2B + transition"), (4.0, "Δ = 2B (spectra touch)")]),
)


# ============================================================================ E2


def _run_noise(snr_db, trial, msgs, rng) -> TrialOutput:
    tx = transmit(_audios(msgs), _stations(), SPEC.fs, SPEC.message_bw, noise_band_snr_db=snr_db, rng=rng)
    rx = CoherentReceiver(SPEC.fs, BASE_RX)
    ya = rx.demodulate(tx.mixture, 6000.0).audio
    # noise-only path: measures the output noise exactly (the receiver is linear)
    yn = rx.demodulate(tx.noise, 6000.0).audio
    ys = rx.demodulate(tx.components["alpha"], 6000.0).audio
    base = {"band_snr_db": snr_db, "trial": trial,
            "measured_out_snr_db": float(10 * np.log10(np.mean(ys**2) / np.mean(yn**2)))}
    return TrialOutput([_score(base, "Alpha output (measured)", ya, msgs, "alpha")], {"alpha_out": ya, "mixture": tx.mixture})


_LPF = CoherentReceiver(SPEC.fs, BASE_RX).lpf

E2 = Experiment(
    key="e2_noise_level",
    lead="Xayitmetova Malika",
    factor="Channel noise level (white Gaussian), stated as SNR inside Alpha's band 4–8 kHz",
    question="How does noise affect the recovered speech?",
    prediction=(
        "Coherent DSB-SC detection: the in-phase noise component survives, the quadrature one is "
        "rejected, while the signal power doubles, so SNR_out = SNR_band + 3.0 dB. The LPF's real "
        f"noise bandwidth ({_LPF.enbw():.0f} Hz) is a bit wider than B = 2000 Hz, costing "
        f"{10 * np.log10(_LPF.enbw() / 2000):.2f} dB. Prediction: output SI-SDR follows a straight "
        "line of slope 1 dB/dB, about +2.5 dB above the input SNR, with no threshold effect "
        "(unlike envelope detection of AM). Speech should remain understandable down to roughly "
        "0 dB band SNR and be very hard to follow at −10 dB."
    ),
    settings=[30.0, 20.0, 10.0, 5.0, 0.0, -5.0, -10.0],
    x_key="band_snr_db",
    x_label="Input SNR in Alpha's band (dB)",
    run_trial=_run_noise,
    plot_kwargs=dict(invert_x=True),
)


# ============================================================================ E3

_E3_SERIES = {
    "Kaiser 80 dB LPF + channel BPF, 16-bit WAV (baseline)": (BASE_RX, True),
    "same receiver, float mixture (no 16-bit quantisation)": (BASE_RX, False),
    "naive 31-tap LPF, no BPF, 16-bit WAV": (replace(BASE_RX, lowpass="naive", channel_bandpass=False), True),
}


def _run_neighbour(gain_db, trial, msgs, rng) -> TrialOutput:
    rows, audio = [], {}
    base = {"bravo_gain_db": gain_db, "trial": trial}
    for name, (cfg, pcm) in _E3_SERIES.items():
        tx = transmit(_audios(msgs), _stations(bravo_gain_db=gain_db), SPEC.fs, SPEC.message_bw, pcm16=pcm,
                      rng=np.random.default_rng(rng.integers(1 << 31)))
        rx = CoherentReceiver(SPEC.fs, cfg)
        y = rx.demodulate(tx.mixture, 6000.0).audio
        ya = rx.demodulate(tx.components["alpha"], 6000.0).audio
        yb = rx.demodulate(tx.components["bravo"], 6000.0).audio
        # whatever is left after removing both stations' contributions is quantisation noise
        rows.append(_score(base, name, y, msgs, "alpha",
                           sir_db=power_ratio_db(ya, yb),
                           sqnr_db=power_ratio_db(ya, y - ya - yb) if pcm else float("nan")))
        if not audio:
            audio = {"alpha_out": y, "mixture": tx.mixture}
        elif "naive" in name:
            audio["alpha_out_naive"] = y
    return TrialOutput(rows, audio)


E3 = Experiment(
    key="e3_neighbour_strength",
    lead="Lobar & Malika (joint)",
    factor="Bravo transmit level relative to Alpha (carriers fixed at 6 / 14 kHz)",
    question="Can a loud adjacent station leak into the output?",
    prediction=(
        "After mixing, Bravo sits at 8 ± 2 kHz and 20 ± 2 kHz, i.e. ≥ 3.5 kHz inside the LPF stop-band. "
        "With an 80 dB Kaiser LPF plus an 80 dB channel band-pass, leakage should stay below "
        "≈ −(80 + 80 − G) dB, i.e. invisible for every G tested. Prediction: the real limit is "
        "the 16-bit WAV file, not the filters. The file is normalised to the loud Bravo peak, so "
        "Alpha is coded with ~G dB fewer bits: the quantisation-noise floor (~6 dB per bit) rises "
        "1 dB per dB of G and output SI-SDR should fall ~1 dB/dB once G exceeds ~20 dB. "
        "Diagnostics: (i) the same receiver on a float (unquantised) mixture should NOT degrade; "
        "(ii) a naive 31-tap rectangular-window LPF (~21 dB stop-band) without the channel "
        "band-pass should leak audibly already at G ≈ 0–10 dB."
    ),
    settings=[0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    x_key="bravo_gain_db",
    x_label="Bravo level relative to Alpha G (dB)",
    run_trial=_run_neighbour,
)


# ============================================================================ extensions


def _run_phase(phase_deg, trial, msgs, rng) -> TrialOutput:
    tx = transmit(_audios(msgs), _stations(alpha_phase=np.deg2rad(phase_deg)), SPEC.fs, SPEC.message_bw,
                  noise_band_snr_db=30.0, rng=rng)
    base = {"phase_deg": phase_deg, "trial": trial}
    rows, audio = [], {"mixture": tx.mixture}
    for name, mode in (("known-carrier receiver (assumes phase 0)", "known"), ("blind carrier recovery", "blind")):
        y = CoherentReceiver(SPEC.fs, replace(BASE_RX, phase_mode=mode)).demodulate(tx.mixture, 6000.0).audio
        rows.append(_score(base, name, y, msgs, "alpha"))
        audio[f"alpha_out_{mode}"] = y
    audio["alpha_out"] = audio["alpha_out_known"]
    return TrialOutput(rows, audio)


X1 = Experiment(
    key="x1_carrier_phase_error",
    lead="Team (extension)",
    factor="Carrier phase error θ at the transmitter (receiver assumes θ = 0); band SNR 30 dB",
    question="What happens when the baseline assumption 'known phase' is violated?",
    prediction=(
        "Known-carrier output = x(t)·cos θ. SI-SDR is scale-invariant, so a constant cos θ "
        "costs nothing until the attenuated speech meets the fixed noise floor: the output SNR "
        "drops by 20·log10|cos θ| (−1.2 dB at 30°, −6 dB at 60°, −15 dB at 80°) and at exactly 90° "
        "the speech disappears completely (failure case). The blind receiver (squaring loop + I/Q "
        "phase tracking) should be flat for all θ."
    ),
    settings=[0.0, 30.0, 60.0, 80.0, 90.0],
    x_key="phase_deg",
    x_label="Carrier phase error θ (degrees)",
    run_trial=_run_phase,
)


def _run_freq(df_hz, trial, msgs, rng) -> TrialOutput:
    tx = transmit(_audios(msgs), _stations(alpha_df=df_hz), SPEC.fs, SPEC.message_bw,
                  noise_band_snr_db=30.0, rng=rng)
    base = {"freq_offset_hz": df_hz, "trial": trial}
    rows, audio = [], {"mixture": tx.mixture}
    for name, mode in (("known-carrier receiver (assumes 6000 Hz)", "known"), ("blind carrier recovery", "blind")):
        y = CoherentReceiver(SPEC.fs, replace(BASE_RX, phase_mode=mode)).demodulate(tx.mixture, 6000.0).audio
        rows.append(_score(base, name, y, msgs, "alpha"))
        audio[f"alpha_out_{mode}"] = y
    audio["alpha_out"] = audio["alpha_out_known"]
    return TrialOutput(rows, audio)


X2 = Experiment(
    key="x2_carrier_frequency_offset",
    lead="Team (extension)",
    factor="Carrier frequency error Δf at the transmitter; band SNR 30 dB",
    question="What does a slightly wrong carrier frequency do?",
    prediction=(
        "Known-carrier output = x(t)·cos(2πΔf·t): a slow 'fading' that silences the speech every "
        "1/(2Δf) s. Even Δf = 0.1 Hz fades the voice out every 5 s; the time-varying gain is a "
        "distortion that SI-SDR penalises heavily, so we predict a sharp loss already for "
        "Δf ≥ 0.1 Hz. The blind receiver estimates the carrier from the 2fc line of r²(t) "
        "(resolution ≈ fs/N_fft ≈ 0.01 Hz) and should stay flat."
    ),
    settings=[0.0, 0.1, 0.5, 2.0, 10.0],
    x_key="freq_offset_hz",
    x_label="Carrier frequency error Δf (Hz)",
    run_trial=_run_freq,
)

EXPERIMENTS: dict[str, Experiment] = {e.key: e for e in (E1, E2, E3, X1, X2)}


# ============================================================================ runner


def run_experiment(exp: Experiment, out_root: Path, messages: list[dict[str, Message]] | None = None) -> dict:
    from . import plotting

    out = Path(out_root) / exp.key
    (out / "audio").mkdir(parents=True, exist_ok=True)
    messages = messages or [trial_messages(t) for t in range(N_TRIALS)]
    exp_idx = list(EXPERIMENTS).index(exp.key)
    rows: list[dict] = []
    examples: dict = {}
    for si, setting in enumerate(exp.settings):
        for trial, msgs in enumerate(messages):
            rng = np.random.default_rng([exp_idx, si, trial])
            res = exp.run_trial(setting, trial, msgs, rng)
            for r in res.rows:
                r["code_alpha"], r["code_bravo"] = msgs["alpha"].code, msgs["bravo"].code
            rows.extend(res.rows)
            if trial == 0:
                examples[setting] = res.audio
                for name, x in res.audio.items():
                    if name.startswith("alpha_out"):
                        write_wav(out / "audio" / f"{exp.x_key}={setting:g}_{name}.wav", x, SPEC.fs)
        log.info("%s: setting %s done", exp.key, setting)

    _write_csv(out / "trials.csv", rows)
    summary = _summarise(exp, rows)
    _write_csv(out / "summary.csv", summary)

    theory, note = None, None
    if exp.key == "e2_noise_level":
        xs = np.linspace(min(exp.settings), max(exp.settings), 50)
        theory = (xs, coherent_snr_theory_db(xs, SPEC.message_bw, _LPF.enbw()),
                  "theory: SNR_band + 3.01 dB + 10·log10(B / ENBW_LPF)")
        dev = [r["si_sdr_db"] - coherent_snr_theory_db(r[exp.x_key], SPEC.message_bw, _LPF.enbw()) for r in rows]
        note = (f"measured − theory: mean {np.mean(dev):+.2f} dB, max |dev| {np.max(np.abs(dev)):.2f} dB "
                f"over {len(dev)} trials\nLPF ENBW = {_LPF.enbw():.0f} Hz (B = {SPEC.message_bw:.0f} Hz)")
    plotting.experiment_plot(out / "result.png", rows, exp.x_key, exp.x_label,
                             f"{exp.lead}: {exp.question}", theory=theory, note=note, **exp.plot_kwargs)
    if all("sir_db" in r for r in rows):
        plotting.experiment_plot(out / "sir.png", rows, exp.x_key, exp.x_label,
                                 f"{exp.lead}: interference only (measured by superposition)",
                                 y_key="sir_db", y_label="Output SIR: wanted / unwanted station (dB)",
                                 **exp.plot_kwargs)
    # spectrograms of the best and worst setting (trial 0) for the success/failure discussion
    first, last = exp.settings[0], exp.settings[-1]
    for tag, s in (("best", first), ("worst", last)):
        plotting.spectrogram(out / f"spectrogram_{tag}.png", examples[s]["alpha_out"], SPEC.fs,
                             f"Recovered Alpha, {exp.x_label} = {s:g} (trial 0)", fmax=4000)
    meta = {k: getattr(exp, k) for k in ("key", "lead", "factor", "question", "prediction", "settings", "x_key")}
    meta["n_trials"] = len(messages)
    meta["summary"] = summary
    (out / "experiment.json").write_text(json.dumps(meta, indent=2))
    return meta


def _summarise(exp: Experiment, rows: list[dict]) -> list[dict]:
    out = []
    series = list(dict.fromkeys(r["series"] for r in rows))
    for s in series:
        for x in exp.settings:
            sel = [r for r in rows if r["series"] == s and r[exp.x_key] == x]
            v = np.array([r["si_sdr_db"] for r in sel])
            row = {"series": s, exp.x_key: x, "n": len(v), "si_sdr_mean": round(float(v.mean()), 2),
                   "si_sdr_min": round(float(v.min()), 2), "si_sdr_max": round(float(v.max()), 2),
                   "si_sdr_std": round(float(v.std(ddof=1)), 2) if len(v) > 1 else 0.0}
            for extra in ("sir_db", "sqnr_db", "measured_out_snr_db"):
                if extra in sel[0]:
                    row[f"{extra}_mean"] = round(float(np.mean([r[extra] for r in sel])), 2)
            out.append(row)
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
