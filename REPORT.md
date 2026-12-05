# Radio Access-Code Challenge — Technical Report

**Course:** Signals and Systems, Fall 2026 (Prof. Khodjaev) · **Option B**
**Team Cherry Cult:** Rixsitillaeva Lobar (U2410207, E1 lead) · Xayitmetova Malika (U2410274, E2 lead) · E3 led jointly

Every number in this report is produced by `make all`; the matching CSV and JSON files are in `results/`.

---

## 0. Summary

| Requirement (slides 3, 12, 14, 18) | Evidence | Status |
|---|---|---|
| Working signal generator + receiver | `radiocode generate`, `radiocode receive`. The clean demo mix is recovered at **81.9 dB** (Alpha) and **79.0 dB** (Bravo) SI-SDR. | ✅ |
| Validate a small direct DFT | 19/19 numerical checks (max error **2.9·10⁻¹⁴**) and 7/7 analytic checks | ✅ §2 |
| Verify the tone peaks of slide 9 | Measured 5500.00 / 6500.00 / 13000.00 / 15000.00 Hz with amplitude 0.250 (theory 0.25). No carrier line. | ✅ §2.3 |
| 3 controlled experiments (two-person team: E1 and E2 led individually, E3 jointly), ≥3 settings × 3 trials, prediction first | E1 (10 settings), E2 (7), E3 (7 × 3 receiver variants); 3 trials each | ✅ §4 |
| Waveforms, labelled spectra, performance plots | `results/**.png` | ✅ |
| Difficult / failed cases and their causes | Overlapping spectra (E1), naive filter (E3), 90° carrier phase and carrier frequency offset (X1, X2) | ✅ §5 |
| Assigned mix: both codes and audio | Folder 6: **Alpha 56323, Bravo 29448**; audio in `results/received/` ([CODES.md](CODES.md)) | ✅ §3 |

---

## 1. System design

### 1.1 Parameters (slide 11)

| quantity | value | consequence |
|---|---|---|
| sampling rate fs | 48 kHz | Nyquist 24 kHz. The highest frequency in the mix is 14 + 2 = 16 kHz, so nothing aliases. |
| message bandwidth B | 2 kHz | DSB-SC doubles it: each station occupies **fc ± B, i.e. 2B = 4 kHz** |
| carriers | Alpha 6 kHz (4–8 kHz), Bravo 14 kHz (12–16 kHz) | Gap between the bands: 8 → 12 kHz, i.e. **4 kHz of guard band** |

### 1.2 Transmitter (our test-message generator)

1. Each code is spoken by macOS text-to-speech, for example *"Alpha access code. 4, 7, 2, 9, 1. I repeat. 4, 7, 2, 9, 1."*. Alpha and Bravo use different voices.
2. **Band-limit to 0–B.** A 90 dB Kaiser low-pass (pass 1.8 kHz, stop 2.0 kHz) does this, so the message really occupies 0–2 kHz.
3. **DSB-SC:** `s(t) = x(t)·cos(2π fc t)`. Using the modulation theorem, `S(f) = ½[X(f − fc) + X(f + fc)]`.
4. **Sum the stations.** Optionally add white Gaussian noise. Its level is defined as the **SNR inside the receiving station's band**, because that is the SNR the receiver actually experiences.
5. **Quantise to 16-bit PCM**, the same format as the instructor's files. This turns out to matter in E3.

### 1.3 Receiver (slide 10)

| stage | operation | why |
|---|---|---|
| ① channel select | Kaiser band-pass fc ± 2 kHz, 80 dB, 483 taps | Removes the other station before the multiply, as a second line of defence behind the LPF. |
| ② mix | `v(t) = y(t)·2cos(2π fc t) = x(t) + x(t)·cos(4π fc t)` | Moves the wanted copy back to 0 Hz. The factor 2 restores unit gain. |
| ③ low-pass | Kaiser, pass 2.0 kHz, stop 2.5 kHz, 80 dB, 483 taps | Keeps 0–B and rejects the copy at 2fc and every other station |
| delay compensation | Linear phase means a constant delay of (483−1)/2 = 241 samples, which we remove | Output is time-aligned with the clean target, so the scoring is fair |

The number of taps comes from Kaiser's formula, N ≈ (A − 8)/(2.285·Δω), so the attenuation A = 80 dB and the transition width Δf = 500 Hz are explicit design parameters.

**Figures:**
- [`results/demo_clean/alpha_signal_path.png`](results/demo_clean/alpha_signal_path.png) and `bravo_signal_path.png`: the spectrum after every stage.
- `*_waveforms.png`: the same stages in the time domain.
- [`results/demo_clean/mixture_spectrogram.png`](results/demo_clean/mixture_spectrogram.png): the received mix.

![Bravo signal path](results/demo_clean/bravo_signal_path.png)

> **Aliasing observation (Bravo).** After mixing Bravo with 2cos(2π·14k·t), the high copy should sit at 2fc = 28 kHz. That is above fs/2 = 24 kHz, so in the sampled signal it **folds to 48 − 28 = 20 kHz** (panel 3, 18–22 kHz). The fold does no harm because the LPF removes it anyway. It does matter for blind carrier recovery (§6), whose search must look at the folded position.

### 1.4 Metric: SI-SDR

We compare the recovered signal x̂ with the clean target x:

```
SI-SDR = 10·log10( ‖αx‖² / ‖x̂ − αx‖² ),   α = ⟨x̂, x⟩ / ‖x‖²
```

It ignores overall gain and sign. A playback-volume difference, or a 180° phase flip, does not change what you hear, so it should not change the score. Everything else counts as error: noise, the other station leaking in, filter distortion, and quantisation.

To find **which** error dominates, we use the receiver's linearity. We feed each component (wanted station, unwanted station, noise, quantisation error) through the receiver **separately** and compare output powers. This gives the output SIR, SNR and SQNR.

---

## 2. Fourier foundations

### 2.1 Direct DFT validation (`results/dft/`)

`dft_direct` types out `X[m] = Σ x[n]·e^{−j2πmn/N}` as a double loop. `dft_matrix` computes the same sum as **X = W·x**. Both are checked against `numpy.fft.fft` on impulse, DC, on-bin cosine, off-bin cosine, random real and random complex signals (N = 8, 16, 64, 100):

- **Agreement with the FFT:** worst error 2.9·10⁻¹⁴, relative to the largest |X|. This is floating-point round-off.
- **Inverse DFT round-trip** and **Parseval** (Σ|x|² = (1/N)·Σ|X|²) both hold to about 10⁻¹⁵.
- **Analytic checks** (not just "matches another library"):
  - impulse → flat spectrum of ones;
  - DC → X[0] = N;
  - cos(k=3) → N/2 at bins 3 and N−3;
  - sin → phase −90°;
  - cos(… + 45°) → phase +45°;
  - circular shift → linear phase e^{−j2πmd/N};
  - real input → X[N−m] = X*[m].
- **Cost:**

  | N | direct loop | matrix | numpy FFT |
  |---|---|---|---|
  | 64 | 0.38 ms | 0.05 ms | 0.003 ms |
  | 512 | 25 ms | 2.6 ms | 0.005 ms |

  This is O(N²) against O(N log N). For our 960 000-sample files, a direct DFT would take about 25 ms × (960000/512)², roughly 1 day. That is why the project uses the library FFT.

![DFT](results/dft/dft_bins_phase_leakage.png)

### 2.2 Bins, magnitude, phase and leakage

- **Bins.** Bin m corresponds to f_m = m·fs/N. Resolution Δf = fs/N is the inverse of the observation time. Each 20 s file has 0.05 Hz bins.
- **Magnitude and phase.** An on-bin cosine of amplitude A shows |X| = A·N/2 in one bin, with phase equal to the cosine's phase (+45° in the figure).
- **Leakage.** A tone between bins (k = 8.5) does not repeat a whole number of times in the window. The DFT then samples the sinc-shaped DTFT away from its zeros, so energy appears in every bin. A Hann window lowers the far sidelobes (−31 dB first sidelobe, −18 dB/octave roll-off) at the cost of a wider main lobe. All our long-signal spectra (Welch PSD) therefore use a Hann window.

### 2.3 Spectral shift: tone verification (slide 9)

Measured with 1 s records, so the bins are 1 Hz and each tone falls exactly on a bin:

| channel | tone | carrier | predicted peaks | measured | amplitude |
|---|---|---|---|---|---|
| A | 500 Hz | 6 kHz | 5 500 / 6 500 Hz | 5 500.00 / 6 500.00 Hz | 0.250 / 0.250 |
| B | 1 000 Hz | 14 kHz | 13 000 / 15 000 Hz | 13 000.00 / 15 000.00 Hz | 0.250 / 0.250 |

The amplitude is 0.25 because cos·cos = ½[cos(diff) + cos(sum)], and the one-sided view halves that again. The bin at fc reads about 10⁻¹⁵, which confirms **the carrier is suppressed**.

![tones](results/tones/tone_verification.png)

---

## 3. Assigned transmission

1. Put the instructor's file in `data/assigned/`.
2. Run `radiocode receive data/assigned/<file>.wav --play`. The receiver first checks fs = 48 kHz and the 20 s duration, then writes the recovered audio and the stage plots.
3. Write both codes, heard independently by both team members, in [CODES.md](CODES.md). Repeat with the noisy version: the codes must match.
**Result for our mix (folder 6):**

| | Alpha (6 kHz) | Bravo (14 kHz) |
|---|---|---|
| **code** | **56323** | **29448** |
| energy fraction in band (clean) | 50.1% | 49.9% |
| blind carrier estimate | 6000.00000 Hz, phase ≈ 0 | 14000.00001 Hz, phase ≈ 0 |
| noisy (0 dB full-band) vs clean recovery | 7.47 dB SI-SDR | 7.42 dB SI-SDR |

The professor's 0 dB is measured over the full 0–24 kHz band, with noise power equal to the combined power of both stations. Each station carries half that power, and its 4 kHz band holds 4/24 of the noise. So the in-band SNR is 10·log10(0.5 / (4/24)) = **4.77 dB**, and §4.2 predicts an output of 4.77 + 2.59 = **7.36 dB**. Measured: 7.42–7.47 dB.

Figures: `results/received/mixture_clean/` (spectrum at every stage, waveforms, spectrograms) and `results/received/mixture_noisy_0dB/`.

4. The demo stand-in (`make demo`, seed 2026, codes Alpha **81063**, Bravo **40363**) is recovered at:
   - clean: 81.9 / 79.0 dB SI-SDR;
   - noisy (5 dB band SNR): 7.6 / 7.7 dB. Theory predicts 7.6 dB (§4.2).

---

## 4. Controlled experiments

**Common protocol:**
- One factor changes; everything else stays at the slide 11 baseline.
- Each setting has 3 trials. A trial is a fixed message pair with different codes and voices:

  | trial | Alpha code (voice) | Bravo code (voice) |
  |---|---|---|
  | 0 | 25868 (Samantha) | 42255 (Daniel) |
  | 1 | 96805 (Karen) | 17810 (Fred) |
  | 2 | 63738 (Daniel) | 76373 (Samantha) |

- The same pairs are reused at every setting, so differences between settings come from the factor, not from the speech.
- Each prediction was written into `experiments.py` **before** the run.
- Plots show the mean, the min–max range and the individual trials.
- Example audio for each setting is in `audio/`.

### 4.1 E1 — Carrier separation (lead: Rixsitillaeva Lobar)

**Question.** When do the channels become hard to separate? Alpha stays at 6 kHz; Bravo moves to 6 kHz + Δ.

**Prediction (written before the run).** The spectra touch at Δ = 2B = 4 kHz. After mixing at 6 kHz, Bravo lands at Δ ± B, so it is fully rejected only while Δ − B is at least the LPF stop edge of 2.5 kHz, i.e. Δ ≥ 4.5 kHz. Expected shape:
- a plateau for Δ ≥ 4.5 kHz;
- a drop between 4.5 and 4 kHz, where only the filter's transition band is involved;
- a collapse below 4 kHz, because **no linear filter can separate overlapping spectra**.

| Δ (kHz) | 8 | 6 | 5 | 4.5 | 4.25 | 4.0 | 3.5 | 3.0 | 2.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Alpha SI-SDR (dB, mean of 3) | 85.9 | 85.2 | 86.1 | 86.0 | 77.4 | 37.9 | 25.1 | 18.4 | 10.2 | 5.1 |
| Alpha output SIR (dB) | 149.9 | 146.9 | 141.5 | 134.6 | 78.7 | 37.9 | 25.1 | 18.4 | 10.2 | 5.1 |

![E1](results/experiments/e1_carrier_separation/result.png)

**Explanation.**
- **Δ ≥ 4.5 kHz.** The SIR exceeds 130 dB, so interference is effectively absent. The SI-SDR plateau of about 86 dB is set by the **16-bit quantisation** of the WAV file, not by Bravo (compare the float run in E3, which reaches 99 dB).
- **4.25 kHz.** Bravo enters the LPF's transition band, giving partial attenuation (78 dB).
- **≤ 4.0 kHz.** The bands overlap, and from here on SI-SDR equals SIR. Interference is the only error left, and it grows as more of Bravo's spectrum enters 0–2 kHz.

The decline is gradual rather than a cliff because speech energy is concentrated below about 1 kHz. Bravo's strongest components (fc_B ± 1 kHz) reach Alpha's band only when Δ ≤ 3 kHz.

**Prediction vs outcome.** The predicted thresholds of 4.5 and 4.0 kHz were confirmed exactly. The drop between 4.5 and 4.0 kHz was **steeper than expected**: 86 → 38 dB, far more than "gradual". At Δ = 4 kHz the spectra touch only at their −25 dB edges, but our 80 dB filter design makes everything else so clean that even this small overlap dominates.

**Failure case (Δ = 2 kHz, `spectrogram_worst.png`).** Bravo is now only 5 dB below Alpha in the output. Its lower sideband (fc_B − f) maps to (Δ − f) after mixing, so it is **frequency-inverted**. Bravo's voice comes through as scrambled, inverted speech on top of Alpha. This is the same effect as the classic speech-inversion scrambler.

### 4.2 E2 — Noise level (lead: Xayitmetova Malika)

**Prediction (written before the run).** In coherent DSB-SC, only the in-phase noise component survives the mixer, while the signal power doubles (x²/2 → x²). So SNR_out = SNR_band + 3.01 dB. The LPF's real equivalent noise bandwidth (ENBW) is 2201 Hz rather than B = 2000 Hz, which costs 0.42 dB, giving a predicted **+2.59 dB**. The slope should be 1 dB per dB, and there should be **no threshold effect**, unlike envelope-detected AM.

| band SNR (dB) | 30 | 20 | 10 | 5 | 0 | −5 | −10 |
|---|---|---|---|---|---|---|---|
| measured SI-SDR (dB) | 32.69 | 22.67 | 12.69 | 7.66 | 2.67 | −2.31 | −7.33 |
| theory (dB) | 32.59 | 22.59 | 12.59 | 7.59 | 2.59 | −2.41 | −7.41 |

![E2](results/experiments/e2_noise_level/result.png)

**Explanation.** Measured minus theory is **+0.08 dB on average, and at most 0.12 dB** over 21 trials. The trial-to-trial spread is below 0.1 dB. The small positive bias exists because the channel BPF and the LPF in cascade remove slightly more noise than the LPF's ENBW alone predicts. There is no threshold: performance degrades smoothly and linearly.

**Listening test.** Files: `results/experiments/e2_noise_level/audio/*.wav`.

| band SNR (dB) | 30 | 20 | 10 | 5 | 0 | −5 | −10 |
|---|---|---|---|---|---|---|---|
| order played (blind) | 7th | 2nd | **1st** | 4th | 5th | 3rd | 6th |
| digits correct (of 5) | 5 | 5 | 4 | 5 | 5 | 5 | 5 |

The blind test was done by Lobar: seven recordings, shuffled and unlabelled, played once each in order A–G; only Claude held the key.

**Result.** The code was understood at every level, down to −10 dB band SNR, where the output SI-SDR is −7.3 dB and the noise is louder than the speech. This fits the prediction that coherent detection has no threshold. Speech also stays intelligible below 0 dB, because the ear picks out the voiced harmonics from broadband noise.

**The one miss is not a noise effect.** It came at 10 dB, the first recording played: the first digit was missed. Every noisier recording got 5/5, so the cause is the start of the test (attention, not yet knowing when the speech begins), not the noise.

**Limitation.** All seven recordings carry the same code (trial 0), so after the first one the listener knows what to expect. The −5 and −10 dB results are therefore optimistic. A fair repeat would use a different code per recording.

### 4.3 E3 — Neighbour-channel strength (led jointly: Lobar and Malika)

**Prediction (written before the run).**
- **Filters are not the limit.** After mixing, Bravo lands at 8 ± 2 kHz and 20 ± 2 kHz. Both are deep in the stop-band of an 80 dB BPF followed by an 80 dB LPF.
- **The 16-bit file is the limit.** The WAV is peak-normalised to the loud Bravo, so Alpha gets about G dB fewer bits. Expect a loss of 1 dB per dB of G.
- **Diagnostic (i), float mixture:** should not degrade.
- **Diagnostic (ii), naive 31-tap rectangular LPF with no BPF:** should leak audibly at G ≈ 0–10 dB.

| G (dB) | 0 | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|---|
| **baseline, 16-bit**: SI-SDR | 85.9 | 79.4 | 70.6 | 60.7 | 50.7 | 40.7 | 30.6 |
| ↳ output SQNR (quantisation only) | 86.1 | 79.5 | 70.6 | 60.7 | 50.7 | 40.7 | 30.6 |
| ↳ output SIR (Bravo leakage only) | 149.9 | 139.9 | 129.9 | 119.9 | 109.9 | 99.9 | 89.9 |
| **same receiver, float mix**: SI-SDR | 99.1 | 99.1 | 99.1 | 99.0 | 98.6 | 96.0 | 89.2 |
| **naive LPF, no BPF**: SI-SDR | 28.6 | 22.7 | 13.5 | 3.5 | −6.5 | −16.5 | −26.5 |
| ↳ output SIR | 33.5 | 23.5 | 13.5 | 3.5 | −6.5 | −16.5 | −26.5 |

![E3](results/experiments/e3_neighbour_strength/result.png)

**Explanation.**
- **Baseline.** The decomposition settles the cause: SI-SDR equals SQNR to within 0.2 dB, while the SIR is 60–120 dB higher. **The loss is entirely 16-bit quantisation, falling exactly 1 dB per dB.** Even at G = 60 dB (Bravo a million times more powerful), Alpha is still at 30 dB, which is perfectly intelligible.
- **Float mixture.** Quantisation is removed, so the true filter-leakage floor appears: SIR = 149.9 − G dB, reaching 89 dB at G = 60.
- **Naive receiver.** This is the **failure case**. With a rectangular window the stop-band is only about 21 dB, and without the BPF there is no second line of defence. Leakage follows SIR = 33.5 − G. Bravo is as loud as Alpha at G ≈ 33 dB and drowns it beyond that. At G = 0 the SI-SDR (28.6 dB) is even below the SIR (33.5 dB). The rest is linear distortion: a 31-tap filter has a sloping pass-band that attenuates Alpha's upper formants.

**Prediction vs outcome.** The prediction was partly wrong. We expected the quantisation loss to begin "once G exceeds ~20 dB". In fact it is visible from G = 0: at G = 0 the baseline already sits at 86 dB, against 99 dB for the float version. Quantisation is the dominant error source at *every* level. It just doesn't matter in practice until G is far above 60 dB.

---

## 5. Difficult and failed cases

| case | symptom | cause (verified) | remedy |
|---|---|---|---|
| Δ < 4 kHz (E1) | Bravo's voice, inverted, audible in Alpha | spectral overlap; no LTI filter can separate overlapping spectra | wider carrier spacing (≥ 2B + filter transition) |
| naive filter, loud neighbour (E3) | Bravo leaks in from G ≈ 20 dB | 21 dB stop-band and no channel BPF | proper FIR design (Kaiser, 80 dB) plus a channel BPF |
| carrier phase 90° (X1) | **silent output** | output is x·cos θ = 0 | blind phase estimation (§6) |
| carrier off by 0.1 Hz (X2) | speech fades in and out every 5 s | output is x·cos(2πΔf·t) | blind frequency estimation (§6) |
| 16-bit file with a 60 dB louder neighbour | quality falls to 30 dB | quantisation; Alpha gets about 10 fewer bits | more bits, or AGC per station before mixing |

---

## 6. Extension: when the baseline assumptions fail (team)

Slide 10 assumes a known carrier **frequency, phase and sample origin**. We tested what happens without that assumption and built a receiver that does not need it.

**Blind carrier recovery (`--phase blind`):**

1. **Squaring loop.**
   - A DSB-SC signal has no carrier line, but y² = x²·(1 + cos(4πfc·t + 2θ))/2 has one at **2fc**, because mean(x²) > 0.
   - The peak is found in a zero-padded FFT and refined with parabolic interpolation.
   - For Bravo, 2fc = 28 kHz is aliased to 20 kHz, and the search accounts for the fold.
   - The line stands 38–50 dB above the floor.
2. **I/Q tracking.**
   - I = x·cos θ and Q = x·sin θ. Because x is real, the (I, Q) points lie on a line at angle θ.
   - The angle is estimated per 0.25 s block from the principal axis, using the angle-doubling trick: atan2(2⟨IQ⟩, ⟨I²⟩ − ⟨Q²⟩) = 2θ.
   - A weighted straight-line fit across blocks then tracks any residual frequency error.

| X1: phase error θ | 0° | 30° | 60° | 80° | 90° |
|---|---|---|---|---|---|
| predicted loss 20·log10\|cos θ\| | 0 | −1.25 | −6.02 | −15.2 | −∞ |
| known-carrier receiver (dB) | 32.68 | 31.41 (−1.27) | 26.66 (−6.02) | 17.44 (−15.24) | **−53.2** |
| blind receiver (dB) | 32.68 | 32.67 | 32.67 | 32.68 | 32.66 |

| X2: frequency error Δf | 0 | 0.1 Hz | 0.5 Hz | 2 Hz | 10 Hz |
|---|---|---|---|---|---|
| known-carrier receiver (dB) | 32.7 | **−14.9** | −17.0 | −24.0 | −33.3 |
| blind receiver (dB) | 32.7 | 32.7 | 32.7 | 32.7 | 32.7 |

The measured phase loss matches 20·log10|cos θ| to within 0.04 dB. A carrier just 0.1 Hz off already destroys the known-carrier output; the blind receiver is unaffected. Plots are in `results/experiments/x1_*` and `x2_*`.

---

## 7. Reproducibility

- `make setup && make all` regenerates every figure, table and audio file. The seeds are fixed.
- `make test` runs 21 unit tests. Each pins down one claim of this report: DFT correctness, peak locations, filter specification, the +3 dB coherent gain, the cos θ loss, aliased-carrier estimation, the quantisation slope, and the overlap failure.
- Environment used: Python 3.11, numpy 2.4, scipy 1.17, matplotlib 3.11, macOS `say` for speech.

## 8. Limitations and next steps

- SI-SDR is an objective proxy for intelligibility. The listening table in §4.2 is the human check.
- The generator's TTS speech is cleaner than real recordings. The instructor's mixes may have a different level or crest factor, but the receiver is level-independent.
- The blind receiver fits a single straight line to the phase. Drifting oscillators would need a proper Costas loop (a PLL).

## 9. Contributions and AI-use statement

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md).
