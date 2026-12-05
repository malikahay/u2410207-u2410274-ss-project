# Assigned transmission: recovered codes

Mix number (from instructor): **6**  ·  files: `data/assigned/mixture_clean.wav`, `data/assigned/mixture_noisy_0dB.wav`

Command: `radiocode receive data/assigned/mixture_clean.wav --play`  (if a channel is silent or fades: add `--phase blind`)

| station | carrier | heard by Lobar | heard by Malika | **agreed code** | recovered audio |
|---|---|---|---|---|---|
| Alpha | 6 kHz  | 56323 | 56323 | **56323** | `results/received/mixture_clean/alpha_recovered.wav` |
| Bravo | 14 kHz | 29448 | 29448 | **29448** | `results/received/mixture_clean/bravo_recovered.wav` |

Noisy challenge version, 0 dB full-band SNR (same codes expected):

| station | heard (noisy) | matches clean? | recovered audio |
|---|---|---|---|
| Alpha | 56323 | yes | `results/received/mixture_noisy_0dB/alpha_recovered.wav` |
| Bravo | 29448 | yes | `results/received/mixture_noisy_0dB/bravo_recovered.wav` |

Evidence that the recovery is correct, independent of listening:
- 50.1% / 49.9% of the input energy lies in the Alpha (4–8 kHz) and Bravo (12–16 kHz) bands, 0.02% outside them.
- Blind carrier recovery finds 6000.00000 Hz and 14000.00001 Hz with phase ≈ 0, matching `receiver_parameters.json`.
- The noisy recovery matches the clean one at 7.47 dB (Alpha) and 7.42 dB (Bravo) SI-SDR; theory predicts 7.36 dB (4.77 dB band SNR + 2.59 dB coherent gain).
