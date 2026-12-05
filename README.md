# Radio Access-Code Challenge — DSB-SC AM receiver

Signals and Systems, Fall 2026 — term project, **option B**.

Two radio stations (Alpha at 6 kHz, Bravo at 14 kHz) each broadcast a spoken
five-digit code using DSB-SC AM. Both share one 20 s, 48 kHz mono WAV file.
This project generates its own test transmissions with known codes, recovers each station
with a coherent receiver, validates a hand-written DFT, and runs three controlled experiments
(plus two extensions) with predictions written before each run.

The full write-up is in [REPORT.md](REPORT.md). The team presentation is in [presentation/](presentation/radio-access-code-presentation.pdf) (PDF; the same deck as HTML: `presentation/radio-access-code-presentation.html`). Viva preparation notes (in Russian) are in [VIVA_PREP_RU.md](VIVA_PREP_RU.md); the remaining to-do list is in [TODO_RU.md](TODO_RU.md).

```
message x(t) ──► × cos(2π fc t) ──► Σ stations + noise ──► 16-bit WAV
   0–2 kHz         DSB-SC              r(t)
                                         │
       ┌─────────────────────────────────┘
       ▼
 channel BPF fc±2 kHz ──► × 2cos(2π fc t) ──► LPF 2 kHz ──► x̂(t) ──► play, read the code
 (483-tap Kaiser, 80 dB)                      (483-tap Kaiser, 80 dB, zero delay)
```

## Quick start

```bash
make setup          # creates .venv (Python ≥ 3.10) and installs numpy/scipy/matplotlib/pytest
make test           # 21 unit tests, ~1 s
make all            # DFT check, tone test, demo mix, all experiments (~1 min)
```

**Recover the instructor's mix.** Copy the file to `data/assigned/`, then run:

```bash
.venv/bin/radiocode receive data/assigned/<our_file>.wav --play
```

This writes `alpha_recovered.wav`, `bravo_recovered.wav`, the spectrum at each receiver stage,
waveforms, spectrograms and `receive_report.json` to `results/received/<file>/`.
Listen to both recovered files and write the codes in [CODES.md](CODES.md).
If a channel comes out silent or fading, run the command again with `--phase blind` (see REPORT §6).

## Commands

| command | what it does | output |
|---|---|---|
| `radiocode validate-dft` | Compares the direct DFT (double loop and matrix) with `numpy.fft` on 19 signals. Also checks 7 analytic properties and measures run time. | `results/dft/` |
| `radiocode verify-tones` | Runs the slide 9 tone test: checks that the predicted peaks appear at 5.5/6.5 and 13/15 kHz. | `results/tones/` |
| `radiocode generate --out DIR [--alpha-code 12345] [--noise-snr 5] [--bravo-fc …] [--bravo-gain-db …] [--alpha-phase-deg …]` | Our own test-message generator. Speaks the codes with macOS `say`, falling back to formant pseudo-speech elsewhere. Writes a clean mix and an optional noisy one, plus the truth files. | `DIR/mix_*.wav`, `DIR/truth/` |
| `radiocode receive MIX.wav [--phase known\|blind] [--truth meta.json] [--play]` | Recovers both stations. Pass `--truth` to score the output against the known clean messages. | `results/received/…` |
| `radiocode experiment all\|e1_…\|e2_…\|e3_…\|x1_…\|x2_…` | Runs the controlled experiments. | `results/experiments/<key>/` |
| `radiocode all` | Runs everything end to end. | |

Each experiment folder contains:
- `trials.csv`: every trial.
- `summary.csv`: mean, min, max and std per setting.
- `experiment.json`: the prediction and the settings.
- `result.png` and, where it applies, `sir.png`.
- best-case and worst-case spectrograms.
- `audio/`: one recovered example per setting, for listening.

## Repository layout

```
src/radiocode/
  config.py       system constants from the assignment sheet (fs, B, carriers)
  dft.py          direct DFT (loop + matrix), validation, timing
  filters.py      Kaiser FIR design, zero-delay application, ENBW
  messages.py     test-message generator (TTS speech, band-limited to 2 kHz)
  transmitter.py  DSB-SC modulation, multi-station mixing, band-referenced noise, 16-bit WAV
  receiver.py     coherent receiver + blind carrier recovery (squaring loop + I/Q phase tracking)
  metrics.py      SI-SDR, output SIR, coherent-detection SNR theory
  experiments.py  E1–E3, X1–X2: predictions, settings, trial protocol, runner
  plotting.py     all figures (labelled axes, units)
  cli.py          command-line interface
tests/test_dsp.py one test per claim made in the report
```

## Engineering decisions

- **Reproducible.** Every random draw is seeded by (experiment, setting, trial), so `make all` gives the same numbers on any machine.
- **Controlled.** One factor changes per experiment. The same three message pairs are reused at every setting, so settings are compared on the same speech.
- **Linear-phase FIR filters with the delay removed.** The output lines up sample for sample with the clean target, so the error metric measures distortion, not a time shift.
- **Errors decomposed by superposition.** The receiver is linear, so we pass each station, the noise and the quantisation error through it separately. That shows *which* mechanism limits quality, not just how much.
- **Tests pin down the report's claims.** Examples: the +3 dB coherent gain, the cos θ phase loss, the 1 dB-per-dB quantisation floor, and the aliased squaring-loop line.

## Requirements

Python ≥ 3.10, numpy ≥ 2.0, scipy, matplotlib. macOS `say` gives real speech; without it, a formant pseudo-speech fallback is used.
