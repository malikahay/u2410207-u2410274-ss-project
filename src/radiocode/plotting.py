"""All figures. Every axis is labelled with a quantity and a unit."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

from .filters import FIR  # noqa: E402

COLORS = {"alpha": "#1f6f8b", "bravo": "#c8553d", "noise": "#8a8a8a", "lpf": "#2a9d55", "theory": "#444444"}
SERIES_COLORS = ["#1f6f8b", "#c8553d", "#2a9d55", "#7b4fa0", "#d9a21b"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold",
})


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def psd_db(x: np.ndarray, fs: float, nperseg: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density in dB (re: max), one-sided."""
    f, p = signal.welch(x, fs, nperseg=min(nperseg, x.size), window="hann")
    p_db = 10 * np.log10(np.maximum(p, 1e-30))
    return f, p_db - p_db.max()


def amplitude_spectrum(x: np.ndarray, fs: float, window: str = "hann") -> tuple[np.ndarray, np.ndarray]:
    """|X(f)| scaled so a cosine of amplitude A reads A/2 at +f (one-sided view shows A/2 per line)."""
    w = signal.get_window(window, x.size)
    X = np.fft.rfft(x * w)
    return np.fft.rfftfreq(x.size, 1 / fs), np.abs(X) / np.sum(w)


# ----------------------------------------------------------------------------- slide 9


def tone_verification(path, fs, n, tones, carriers, peaks_found) -> Path:
    """Spectrum of the tone test (slide 9) with predicted vs measured peaks."""
    from .messages import tone

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    mix = np.zeros(n)
    for name, ft, fc in zip(("alpha", "bravo"), tones, carriers):
        mix += tone(ft, n, fs) * np.cos(2 * np.pi * fc * np.arange(n) / fs)
    msg = tone(tones[0], n, fs) + tone(tones[1], n, fs)
    for ax, sig, title in ((axes[0], msg, "Messages before modulation: 500 Hz (Alpha) + 1 kHz (Bravo)"),
                           (axes[1], mix, "After DSB-SC: Alpha on 6 kHz, Bravo on 14 kHz")):
        f, A = amplitude_spectrum(sig, fs)
        ax.plot(f / 1e3, A, color="#333", lw=1)
        ax.set_title(title)
        ax.set_ylabel("Amplitude |X(f)| (linear)")
    carrier_of = dict(zip(("alpha", "bravo"), carriers))
    for (name, f_pred, f_meas, amp) in peaks_found:
        right = f_meas > carrier_of[name]
        axes[1].annotate(f"{f_meas / 1e3:.3f} kHz\n(pred. {f_pred / 1e3:.1f})", (f_meas / 1e3, amp),
                         textcoords="offset points", xytext=(8 if right else -8, 10),
                         ha="left" if right else "right", fontsize=8, color=COLORS[name])
    for fc, name in zip(carriers, ("alpha", "bravo")):
        axes[1].axvline(fc / 1e3, color=COLORS[name], ls=":", lw=1)
        axes[1].text(fc / 1e3, 0.12, f"fc = {fc / 1e3:.0f} kHz\n(no carrier line:\nsuppressed carrier)",
                     color=COLORS[name], fontsize=8, ha="center",
                     bbox=dict(boxstyle="round", fc="white", ec="none", alpha=0.9))
    axes[1].set_xlabel("Frequency f (kHz)")
    axes[1].set_xlim(0, fs / 2e3)
    axes[1].set_ylim(0, 0.32)
    return _save(fig, path)


# ----------------------------------------------------------------------------- signal path


def signal_path(path, stages: dict[str, np.ndarray], fs: float, fc: float, B: float, lpf: FIR, name: str,
                target: np.ndarray | None = None) -> Path:
    """Spectrum at every receiver stage for one station."""
    c = COLORS.get(name, "#333")
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    f, p = psd_db(stages["received"], fs)
    ax = axes[0]
    ax.plot(f / 1e3, p, color="#333", lw=0.9)
    ax.set_title("1. Received mixture r(t): both stations (each 2B = 4 kHz wide)")
    for fcx, nm in ((6e3, "Alpha"), (14e3, "Bravo")):
        ax.axvspan((fcx - B) / 1e3, (fcx + B) / 1e3, alpha=0.08, color="k")
        ax.text(fcx / 1e3, 3, nm, ha="center", fontsize=9)

    f, p = psd_db(stages["selected"], fs)
    axes[1].plot(f / 1e3, p, color=c, lw=0.9)
    axes[1].set_title(f"2. After channel band-pass {(fc - B) / 1e3:.0f}-{(fc + B) / 1e3:.0f} kHz: one station selected")

    f, p = psd_db(stages["mixed"], fs)
    axes[2].plot(f / 1e3, p, color=c, lw=0.9)
    fl, hl = lpf.response()
    axes[2].plot(fl / 1e3, hl, color=COLORS["lpf"], lw=1.4, label=f"LPF |H(f)| ({lpf.numtaps} taps)")
    axes[2].set_title(f"3. After x 2cos(2π·{fc / 1e3:.0f}k·t): copies at 0 Hz (wanted) and 2fc = {2 * fc / 1e3:.0f} kHz")
    if 2 * fc > fs / 2:
        axes[2].annotate(f"2fc = {2 * fc / 1e3:.0f} kHz > fs/2:\nfolded to {(fs - 2 * fc) / 1e3:.0f} kHz",
                         ((fs - 2 * fc) / 1e3, -20), fontsize=8, ha="center", xytext=(0, 15),
                         textcoords="offset points")
    axes[2].legend(loc="center", fontsize=8)

    f, p = psd_db(stages["recovered"], fs)
    axes[3].plot(f / 1e3, p, color=c, lw=0.9, label="recovered x̂(t)")
    if target is not None:
        ft, pt = psd_db(target, fs)
        axes[3].plot(ft / 1e3, pt, color="k", lw=0.7, ls="--", label="clean target x(t)")
        axes[3].legend(loc="upper right", fontsize=8)
    axes[3].set_title("4. After low-pass (B = 2 kHz): recovered speech")
    axes[3].set_xlabel("Frequency f (kHz)")
    for ax in axes:
        ax.set_ylabel("PSD (dB re max)")
        ax.set_ylim(-120, 8)
        ax.set_xlim(0, fs / 2e3)
    fig.suptitle(f"Signal path - {name.capitalize()} (fc = {fc / 1e3:.0f} kHz)", fontweight="bold")
    return _save(fig, path)


def waveforms(path, t0: float, t1: float, fs: float, series: dict[str, np.ndarray], title: str) -> Path:
    i0, i1 = int(t0 * fs), int(t1 * fs)
    t = np.arange(i0, i1) / fs
    fig, axes = plt.subplots(len(series), 1, figsize=(10, 1.8 * len(series) + 0.6), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (label, x), col in zip(axes, series.items(), SERIES_COLORS * 3):
        ax.plot(t * 1e3, x[i0:i1], color=col, lw=0.8)
        ax.set_ylabel("Amplitude")
        ax.set_title(label, loc="left", fontsize=9)
    axes[-1].set_xlabel("Time t (ms)")
    fig.suptitle(title, fontweight="bold")
    return _save(fig, path)


def spectrogram(path, x: np.ndarray, fs: float, title: str, fmax: float = 24_000) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    f, t, S = signal.spectrogram(x, fs, nperseg=1024, noverlap=768)
    S_db = 10 * np.log10(S + 1e-20)
    vmax = S_db.max()
    m = ax.pcolormesh(t, f / 1e3, S_db, vmin=vmax - 90, vmax=vmax, shading="auto", cmap="magma")
    ax.set_ylim(0, fmax / 1e3)
    ax.set_xlabel("Time t (s)")
    ax.set_ylabel("Frequency f (kHz)")
    ax.set_title(title)
    fig.colorbar(m, ax=ax, label="Power (dB)")
    return _save(fig, path)


def filter_responses(path, filters: list[FIR], B: float) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4))
    for flt, col in zip(filters, SERIES_COLORS):
        f, h = flt.response()
        ax.plot(f / 1e3, h, color=col, lw=1.2, label=flt.description)
    ax.axvline(B / 1e3, color="k", ls=":", lw=1)
    ax.set_ylim(-130, 5)
    ax.set_xlim(0, filters[0].fs / 2e3)
    ax.set_xlabel("Frequency f (kHz)")
    ax.set_ylabel("Magnitude |H(f)| (dB)")
    ax.set_title("Receiver filter magnitude responses")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, path)


# ----------------------------------------------------------------------------- DFT


def dft_figure(path, fs: float = 8000.0, N: int = 64) -> Path:
    """Bins, magnitude, phase and leakage illustrated with the direct DFT."""
    from .dft import bin_frequencies, dft_direct

    n = np.arange(N)
    k_on, k_off = 8, 8.5
    x_on = np.cos(2 * np.pi * k_on * n / N + np.pi / 4)
    x_off = np.cos(2 * np.pi * k_off * n / N)
    f = bin_frequencies(N, fs)
    X_on, X_off = dft_direct(x_on), dft_direct(x_off)
    X_off_hann = dft_direct(x_off * np.hanning(N))
    half = slice(0, N // 2 + 1)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    ax.stem(f[half], np.abs(X_on[half]), basefmt=" ")
    ax.set_title(f"On-bin tone k={k_on} ({k_on * fs / N:.0f} Hz): energy in ONE bin")
    ax.set_ylabel("|X[m]|")
    ax.annotate(f"|X|=N/2={N // 2}", (f[k_on], N / 2), xytext=(15, -10), textcoords="offset points")

    ax = axes[0, 1]
    mask = np.abs(X_on) > 1e-6
    ax.stem(f[half][mask[half]], np.angle(X_on[half][mask[half]], deg=True), basefmt=" ")
    ax.set_title("Phase of the on-bin tone (cos(…+45°))")
    ax.set_ylabel("∠X[m] (degrees)")
    ax.set_ylim(-180, 180)
    ax.set_xlim(0, fs / 2)

    ax = axes[1, 0]
    ax.stem(f[half], 20 * np.log10(np.abs(X_off[half]) + 1e-12), basefmt=" ", label="rectangular")
    ax.plot(f[half], 20 * np.log10(np.abs(X_off_hann[half]) + 1e-12), "o-", color=COLORS["bravo"], ms=3,
            label="Hann window")
    ax.set_title(f"Off-bin tone k={k_off} ({k_off * fs / N:.1f} Hz): LEAKAGE")
    ax.set_ylabel("|X[m]| (dB)")
    ax.set_ylim(-80, 40)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for k, col in ((k_on, COLORS["alpha"]), (k_off, COLORS["bravo"])):
        fine = np.abs(np.fft.fft(np.cos(2 * np.pi * k * n / N), 64 * N))[: 32 * N]
        ax.plot(np.arange(32 * N) / (64 * N) * fs, 20 * np.log10(fine + 1e-12), color=col, lw=0.8,
                label=f"DTFT of tone k={k}")
    ax.plot(f[half], 20 * np.log10(np.abs(X_off[half]) + 1e-12), "o", color=COLORS["bravo"], ms=4,
            label="DFT samples (k=8.5)")
    ax.set_xlim(500, 1650)
    ax.set_ylim(-45, 35)
    ax.set_title("Why: the DFT samples the sinc-shaped DTFT every fs/N Hz")
    ax.legend(fontsize=8)
    for a in axes.ravel():
        a.set_xlabel(f"Frequency f (Hz)   [bin spacing fs/N = {fs / N:.0f} Hz]")
    return _save(fig, path)


def dft_timing(path, rows: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    N = np.array([r["N"] for r in rows])
    for key, col, lab in (("direct_loop", COLORS["bravo"], "direct DFT (double loop)"),
                          ("matrix", COLORS["alpha"], "direct DFT (matrix W·x)"),
                          ("numpy_fft", COLORS["lpf"], "numpy FFT")):
        ax.loglog(N, [r[key] for r in rows], "o-", color=col, label=lab)
    ref = np.array([r["direct_loop"] for r in rows])
    ax.loglog(N, ref[0] * (N / N[0]) ** 2, "k:", lw=1, label="∝ N²")
    ax.set_xlabel("Signal length N (samples)")
    ax.set_ylabel("Run time (s)")
    ax.set_title("Cost: O(N²) direct DFT vs O(N log N) FFT")
    ax.legend(fontsize=8)
    return _save(fig, path)


# ----------------------------------------------------------------------------- experiments


def experiment_plot(path, rows: list[dict], x_key: str, x_label: str, title: str, y_key: str = "si_sdr_db",
                    y_label: str = "Output SI-SDR (dB)", theory: tuple[np.ndarray, np.ndarray, str] | None = None,
                    vlines: list[tuple[float, str]] | None = None, invert_x: bool = False,
                    hline: tuple[float, str] | None = None, note: str | None = None) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    series = list(dict.fromkeys(r["series"] for r in rows))
    for s, col in zip(series, SERIES_COLORS):
        xs = sorted({r[x_key] for r in rows if r["series"] == s})
        vals = [[r[y_key] for r in rows if r["series"] == s and r[x_key] == x] for x in xs]
        mean = np.array([np.mean(v) for v in vals])
        lo = mean - np.array([np.min(v) for v in vals])
        hi = np.array([np.max(v) for v in vals]) - mean
        ax.errorbar(xs, mean, yerr=[lo, hi], fmt="o-", color=col, capsize=4, lw=1.6, label=f"{s} (mean, min-max of trials)")
        for x, v in zip(xs, vals):
            ax.scatter([x] * len(v), v, s=9, color=col, alpha=0.45, zorder=3)
    if theory is not None:
        ax.plot(theory[0], theory[1], "--", color="#e09f3e", lw=2.2, label=theory[2], zorder=5)
    if vlines:  # headroom above the data so the line labels never touch a curve or the frame
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.18 * (y1 - y0))
    for i, (xv, lab) in enumerate(vlines or []):
        ax.axvline(xv, color="k", ls=":", lw=1)
        y0, y1 = ax.get_ylim()
        ax.text(xv, y1 - (0.03 + 0.07 * i) * (y1 - y0), f" {lab} ", va="top", fontsize=8,
                ha="right" if i % 2 == 0 else "left",
                bbox=dict(boxstyle="round", fc="white", ec="none", alpha=0.85))
    if note:
        ax.text(0.02, 0.04, note, transform=ax.transAxes, fontsize=8.5, va="bottom",
                bbox=dict(boxstyle="round", fc="#f4f4f4", ec="#ccc"))
    if hline is not None:
        ax.axhline(hline[0], color="#999", ls="-.", lw=1)
        ax.text(ax.get_xlim()[0], hline[0], f" {hline[1]}", va="bottom", fontsize=8, color="#666")
    if invert_x:
        ax.invert_xaxis()
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    return _save(fig, path)
