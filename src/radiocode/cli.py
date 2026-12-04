"""Command-line interface.

    radiocode validate-dft                 # slide 13: direct DFT vs FFT
    radiocode verify-tones                 # slide 9:  tone test, predicted vs measured peaks
    radiocode generate --out data/demo     # own test-message generator (known codes)
    radiocode receive MIX.wav              # recover Alpha + Bravo, save audio, plots, report
    radiocode experiment all               # E1, E2 (+ extensions X1, X2)
    radiocode all                          # everything above, end to end
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from . import dft, plotting
from .audio_io import play, read_wav, write_wav
from .config import SPEC
from .messages import make_message, random_code, tone
from .metrics import band_power, si_sdr_db
from .receiver import CoherentReceiver, ReceiverConfig
from .transmitter import StationSettings, transmit

log = logging.getLogger("radiocode")
ROOT = Path.cwd()


# ----------------------------------------------------------------------------- validate-dft


def cmd_validate_dft(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checks = dft.validate()
    analytic = dft.analytic_checks()
    timing = dft.timing()
    plotting.dft_figure(out / "dft_bins_phase_leakage.png")
    plotting.dft_timing(out / "dft_timing.png", timing)
    report = {"numerical_checks": dft.checks_as_dicts(checks), "analytic_checks": analytic, "timing_s": timing}
    (out / "dft_validation.json").write_text(json.dumps(report, indent=2))

    lines = ["| case | N | max err vs numpy FFT | matrix vs loop | IDFT round-trip | Parseval | pass |",
             "|---|---|---|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c.case} | {c.N} | {c.max_abs_err_vs_fft:.1e} | {c.max_abs_err_matrix_vs_direct:.1e} | "
                     f"{c.roundtrip_err:.1e} | {c.parseval_rel_err:.1e} | {'✅' if c.passed else '❌'} |")
    lines += ["", "| analytic property | pass |", "|---|---|"]
    lines += [f"| {k} | {'✅' if v else '❌'} |" for k, v in analytic.items()]
    (out / "dft_validation.md").write_text("\n".join(lines) + "\n")
    ok = all(c.passed for c in checks) and all(analytic.values())
    print(f"DFT validation: {sum(c.passed for c in checks)}/{len(checks)} numerical, "
          f"{sum(analytic.values())}/{len(analytic)} analytic checks passed -> {out}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- verify-tones


def find_peaks_near(x: np.ndarray, fs: float, predicted: list[float], search: float = 100.0):
    f, A = plotting.amplitude_spectrum(x, fs)
    found = []
    for fp in predicted:
        sel = np.flatnonzero(np.abs(f - fp) <= search)
        k = sel[np.argmax(A[sel])]
        found.append((float(f[k]), float(A[k])))
    return found


def cmd_verify_tones(args) -> int:
    out = Path(args.out)
    fs, n = SPEC.fs, SPEC.fs  # 1 s -> 1 Hz bins, tones fall exactly on bins
    rows, peaks = [], []
    ok = True
    for name, ft, fc in (("alpha", 500.0, 6000.0), ("bravo", 1000.0, 14000.0)):
        s = tone(ft, n, fs) * np.cos(2 * np.pi * fc * np.arange(n) / fs)
        pred = [fc - ft, fc + ft]
        found = find_peaks_near(s, fs, pred)
        f_all, A_all = plotting.amplitude_spectrum(s, fs)
        carrier_amp = float(A_all[np.argmin(np.abs(f_all - fc))])
        for fp, (fm, am) in zip(pred, found):
            rows.append({"channel": name, "tone_hz": ft, "carrier_hz": fc, "predicted_hz": fp,
                         "measured_hz": fm, "amplitude": round(am, 4), "carrier_bin_amplitude": carrier_amp})
            peaks.append((name, fp, fm, am))
            ok &= abs(fm - fp) < 1e-6 and abs(am - 0.25) < 1e-3
    plotting.tone_verification(out / "tone_verification.png", fs, n, (500.0, 1000.0), (6000.0, 14000.0), peaks)
    (out / "tone_verification.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['channel']:5s}: predicted {r['predicted_hz']:7.0f} Hz  measured {r['measured_hz']:9.2f} Hz  "
              f"amp {r['amplitude']:.3f} (theory 0.25)  carrier-bin amp {r['carrier_bin_amplitude']:.1e}")
    print(f"tone verification {'PASSED' if ok else 'FAILED'} -> {out}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- generate


def cmd_generate(args) -> int:
    rng = np.random.default_rng(args.seed)
    codes = {"alpha": args.alpha_code or random_code(rng), "bravo": args.bravo_code or random_code(rng)}
    msgs = {k: make_message(codes[k], k, SPEC, rng=rng) for k in codes}
    stations = {
        "alpha": StationSettings(args.alpha_fc, 0.0, np.deg2rad(args.alpha_phase_deg), args.alpha_freq_offset),
        "bravo": StationSettings(args.bravo_fc, args.bravo_gain_db),
    }
    out = Path(args.out)
    versions = {"clean": None}
    if args.noise_snr is not None:
        versions["noisy"] = args.noise_snr
    meta_all = {}
    for tag, snr in versions.items():
        tx = transmit({k: m.audio for k, m in msgs.items()}, stations, SPEC.fs, SPEC.message_bw,
                      noise_band_snr_db=snr, rng=np.random.default_rng([args.seed, 7]))
        write_wav(out / f"mix_{tag}.wav", tx.mixture, SPEC.fs)
        meta_all[tag] = tx.meta
    for k, m in msgs.items():
        write_wav(out / "truth" / f"{k}_message.wav", m.audio, SPEC.fs)
    meta = {"codes": codes, "seed": args.seed, "voices": {k: m.voice for k, m in msgs.items()},
            "speech_source": {k: m.source for k, m in msgs.items()}, "versions": meta_all}
    (out / "truth" / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"generated {', '.join(f'mix_{t}.wav' for t in versions)} in {out}  (codes kept in truth/meta.json)")
    return 0


# ----------------------------------------------------------------------------- receive


def cmd_receive(args) -> int:
    x, fs = read_wav(args.mix)
    issues = []
    if fs != SPEC.fs:
        issues.append(f"sample rate {fs} Hz (expected {SPEC.fs})")
    if abs(x.size / fs - SPEC.duration) > 0.5:
        issues.append(f"duration {x.size / fs:.2f} s (expected {SPEC.duration:.0f} s)")
    for msg in issues:
        log.warning("input check: %s", msg)

    out = Path(args.out) if args.out else Path("results/received") / Path(args.mix).stem
    out.mkdir(parents=True, exist_ok=True)
    cfg = ReceiverConfig(phase_mode=args.phase)
    rx = CoherentReceiver(fs, cfg)
    truth = _load_truth(args.truth)

    # spectral diagnostics of the input: where is the energy?
    B = SPEC.message_bw
    total = band_power(x, fs, 0, fs / 2)
    bands = {name: band_power(x, fs, fc - B, fc + B) / total for name, fc in (("alpha", args.alpha_fc), ("bravo", args.bravo_fc))}
    plotting.spectrogram(out / "mixture_spectrogram.png", x, fs, f"Received mixture: {Path(args.mix).name}")

    report = {"input": str(args.mix), "fs": fs, "duration_s": x.size / fs, "input_issues": issues,
              "receiver": vars(cfg) | {"lpf": rx.lpf.description},
              "energy_fraction_in_band": {k: round(v, 4) for k, v in bands.items()}, "channels": {}}
    for name, fc in (("alpha", args.alpha_fc), ("bravo", args.bravo_fc)):
        res = rx.demodulate(x, fc, keep_stages=True)
        wav = write_wav(out / f"{name}_recovered.wav", res.audio, fs)
        ch = {"fc": fc, "audio": str(wav)}
        if res.carrier is not None:
            ch["carrier_estimate"] = vars(res.carrier)
        tgt = truth.get(name)
        if tgt is not None:
            ch["si_sdr_db_vs_truth"] = round(si_sdr_db(tgt, res.audio), 2)
        plotting.signal_path(out / f"{name}_signal_path.png", res.stages, fs, fc, B, rx.lpf, name, target=tgt)
        plotting.spectrogram(out / f"{name}_recovered_spectrogram.png", res.audio, fs,
                             f"Recovered {name.capitalize()} speech", fmax=4000)
        t0 = _first_speech_time(res.audio, fs)
        plotting.waveforms(out / f"{name}_waveforms.png", t0, t0 + 0.03, fs,
                           {"received mixture r(t)": res.stages["received"],
                            f"after band-pass ({fc / 1e3:.0f} kHz ± 2 kHz)": res.stages["selected"],
                            f"after × 2cos(2π·{fc / 1e3:.0f}k·t)": res.stages["mixed"],
                            "after low-pass: recovered x̂(t)": res.stages["recovered"]},
                           f"{name.capitalize()}: waveforms through the receiver (30 ms window)")
        report["channels"][name] = ch
        print(f"{name:5s} fc={fc / 1e3:5.1f} kHz -> {wav}"
              + (f"   SI-SDR vs truth {ch['si_sdr_db_vs_truth']:.1f} dB" if "si_sdr_db_vs_truth" in ch else ""))
        if args.play:
            print(f"  playing {name} ...")
            play(wav)
    (out / "receive_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"report + figures -> {out}\nListen to the two *_recovered.wav files and write the codes in CODES.md")
    return 0


def _load_truth(meta_path: str | None) -> dict[str, np.ndarray]:
    if not meta_path:
        return {}
    d = Path(meta_path).parent
    return {k: read_wav(d / f"{k}_message.wav")[0] for k in ("alpha", "bravo") if (d / f"{k}_message.wav").exists()}


def _first_speech_time(x: np.ndarray, fs: int) -> float:
    env = np.abs(x)
    idx = np.flatnonzero(env > 0.3 * env.max())
    return float(idx[0] / fs) if idx.size else 0.0


# ----------------------------------------------------------------------------- experiments


def cmd_experiment(args) -> int:
    from .experiments import EXPERIMENTS, N_TRIALS, run_experiment, trial_messages

    names = list(EXPERIMENTS) if args.names == ["all"] else args.names
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        print(f"unknown experiment(s) {unknown}; choose from {list(EXPERIMENTS)} or 'all'", file=sys.stderr)
        return 2
    msgs = [trial_messages(t) for t in range(N_TRIALS)]
    for t, m in enumerate(msgs):
        log.info("trial %d: Alpha %s (%s), Bravo %s (%s)", t, m["alpha"].code, m["alpha"].voice,
                 m["bravo"].code, m["bravo"].voice)
    for n in names:
        t0 = time.time()
        meta = run_experiment(EXPERIMENTS[n], Path(args.out), msgs)
        print(f"{n}: {len(meta['settings'])} settings x {meta['n_trials']} trials in {time.time() - t0:.1f} s")
    return 0


# ----------------------------------------------------------------------------- all


def cmd_all(args) -> int:
    rc = cmd_validate_dft(argparse.Namespace(out="results/dft"))
    rc |= cmd_verify_tones(argparse.Namespace(out="results/tones"))
    rc |= cmd_generate(argparse.Namespace(out="data/demo", seed=2026, alpha_code=None, bravo_code=None,
                                          noise_snr=5.0, alpha_fc=6000.0, bravo_fc=14000.0, bravo_gain_db=0.0,
                                          alpha_phase_deg=0.0, alpha_freq_offset=0.0))
    for tag in ("clean", "noisy"):
        rc |= cmd_receive(argparse.Namespace(mix=f"data/demo/mix_{tag}.wav", out=f"results/demo_{tag}",
                                             phase="known", truth="data/demo/truth/meta.json", play=False,
                                             alpha_fc=6000.0, bravo_fc=14000.0))
    rc |= cmd_experiment(argparse.Namespace(names=["all"], out="results/experiments"))
    return rc


# ----------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="radiocode", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("validate-dft", help="validate the direct DFT against numpy FFT")
    s.add_argument("--out", default="results/dft")
    s.set_defaults(fn=cmd_validate_dft)

    s = sub.add_parser("verify-tones", help="slide 9 tone test: predicted vs measured spectral peaks")
    s.add_argument("--out", default="results/tones")
    s.set_defaults(fn=cmd_verify_tones)

    s = sub.add_parser("generate", help="make a test mixture with known codes")
    s.add_argument("--out", default="data/generated")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--alpha-code")
    s.add_argument("--bravo-code")
    s.add_argument("--noise-snr", type=float, help="also write a noisy version with this band SNR [dB]")
    s.add_argument("--alpha-fc", type=float, default=6000.0)
    s.add_argument("--bravo-fc", type=float, default=14000.0)
    s.add_argument("--bravo-gain-db", type=float, default=0.0)
    s.add_argument("--alpha-phase-deg", type=float, default=0.0)
    s.add_argument("--alpha-freq-offset", type=float, default=0.0)
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("receive", help="recover both stations from a mixture WAV")
    s.add_argument("mix")
    s.add_argument("--out")
    s.add_argument("--phase", choices=["known", "blind"], default="known",
                   help="known = baseline assumption (phase 0); blind = estimate carrier freq/phase")
    s.add_argument("--truth", help="truth/meta.json from `generate` to score against the clean messages")
    s.add_argument("--alpha-fc", type=float, default=6000.0)
    s.add_argument("--bravo-fc", type=float, default=14000.0)
    s.add_argument("--play", action="store_true", help="play the recovered audio")
    s.set_defaults(fn=cmd_receive)

    s = sub.add_parser("experiment", help="run controlled experiments")
    s.add_argument("names", nargs="+", help="experiment keys or 'all'")
    s.add_argument("--out", default="results/experiments")
    s.set_defaults(fn=cmd_experiment)

    s = sub.add_parser("all", help="run the whole pipeline end to end")
    s.set_defaults(fn=cmd_all)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
