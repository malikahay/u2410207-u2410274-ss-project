# Contributions and AI-use statement

## Contributions (fill in honestly; each of us must be able to explain every line we list)

Team **Cherry Cult** (two members): one controlled experiment led by each of us.

| student | ID | led experiment | other contributions |
|---|---|---|---|
| Rixsitillaeva Lobar | U2410207 | E1 – carrier separation | e.g. DFT validation (`dft.py`), tone verification |
| Xayitmetova Malika | U2410275 | E2 – noise level | e.g. transmitter / noise model, listening test |
| both | | X1/X2 extensions | presentation, report |

## AI use

AI assistance (Claude, Anthropic) was used during development, as permitted on slide 15:
it drafted the code structure, the experiment runner, the plotting code and a first draft of the report text.

What the team did to verify it (edit to match what you actually did):
- re-derived the key formulas by hand (modulation theorem, +3 dB coherent gain, cos θ phase loss, ENBW, 2fc aliasing);
- ran `make test` (20 tests) and `make all`, and checked every number in REPORT.md against `results/**/summary.csv`;
- listened to the recovered audio and filled in the listening table and CODES.md ourselves, without AI;
- changed predictions/explanations where our own understanding differed.

## Sources

- A. V. Oppenheim, A. S. Willsky, *Signals and Systems*, 2nd ed. — modulation theorem, DSB-SC, sampling.
- S. Haykin, M. Moher, *Communication Systems*, 5th ed. — coherent detection noise analysis, Costas/squaring loops.
- J. F. Kaiser, "Nonrecursive digital filter design using the I0-sinh window function", 1974 — Kaiser FIR formula.
- J. Le Roux et al., "SDR – half-baked or well done?", ICASSP 2019 — SI-SDR metric.
- F. J. Harris, "On the use of windows for harmonic analysis with the DFT", Proc. IEEE 1978 — leakage and windows.
- NumPy / SciPy documentation (`numpy.fft`, `scipy.signal.firwin`, `kaiserord`, `welch`).
