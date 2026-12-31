"""Measure partials of a single piano-like note: frequency, decay rate, amplitude.

Knows only a rough pitch. Inharmonicity is picked up while walking up the partials.
"""
import numpy as np
from scipy.signal import fftconvolve


def track(x, fs, f, spacing):
    """Frequency, decay (1/s) and amplitude at t=0 of the partial nearest `f`."""
    length = int(min(5 * fs / spacing, len(x) / 4))
    win = np.hanning(length + 1)
    win /= win.sum()
    for _ in range(3):
        base = fftconvolve(x * np.exp(-2j * np.pi * f / fs * np.arange(len(x))), win, "valid")
        env = np.abs(base)
        start = int(0.006 * fs) + 1  # skip the hammer contact
        env_db = 20 * np.log10(env + 1e-30)
        # Fit until the partial has dropped 35 dB, or the file ends.
        below = np.nonzero(env_db[start:] < env_db[start] - 35)[0]
        stop = start + (below[0] if len(below) else len(env) - start)
        idx = np.linspace(start, stop - 1, 400).astype(int)
        t = (idx + length / 2) / fs
        phase = np.unwrap(np.angle(base[start:stop]))[idx - start]
        f += np.polyfit(t, phase, 1)[0] / (2 * np.pi)
    slope, level = np.polyfit(t, np.log(env[idx] + 1e-30), 1)
    decay = -slope
    # Undo the gain a decaying sinusoid gets from the window.
    tau = (np.arange(length + 1) - length / 2) / fs
    return f, decay, 2 * np.exp(level) / np.sum(win * np.exp(-decay * tau))


def measure(x, fs, pitch, fmax=10_000.0):
    """List of (n, frequency, decay, amplitude) plus fitted (f0, B)."""
    rows, f0, b = [], pitch, 0.0
    n = 1
    while True:
        guess = n * f0 * np.sqrt(1 + b * n * n)
        if guess > fmax:
            break
        spacing = f0 * (1 + 2 * b * n * n) / np.sqrt(1 + b * n * n)
        f, decay, amp = track(x, fs, guess, spacing)
        ref = max((r[3] for r in rows[-8:]), default=0)
        # Skip partials the hammer position cancels, and lost tracks.
        if amp > 0.03 * ref and abs(f - guess) < 0.3 * spacing and decay > 0:
            rows.append((n, f, decay, amp))
            if len(rows) >= 2:
                ns, fs_ = np.array([r[0] for r in rows], float), np.array([r[1] for r in rows])
                slope, icpt = np.polyfit(ns**2, (fs_ / ns) ** 2, 1)
                f0, b = np.sqrt(icpt), max(slope / icpt, 0.0)
        n += 1
    return rows, f0, b


def cents(a, b):
    return 1200 * np.log2(a / b)
