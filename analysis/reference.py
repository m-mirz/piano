"""Measure the reference recordings and the modal engine in the same way.

Run from the repository root, after fetch_reference.py: .venv/bin/python analysis/reference.py
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import soundfile

from fetch_reference import OUT as REFERENCE
from fetch_reference import SAMPLED
from notes import build, render

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("out/reference")
# Velocity in the model that goes with a layer of the Salamander Grand, from soundboard.py.
VELOCITY = {1: 0.0, 4: 0.2, 8: 0.3, 12: 0.4, 16: 0.6}
HOP = 0.01  # seconds between levels


def key_of(name):
    return 12 * (int(name[-1]) + 1) + ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"].index(name[:-1])


def from_onset(x, fs):
    loud = np.abs(x) > 0.05 * np.abs(x).max()
    return x[max(np.argmax(loud) - int(0.002 * fs), 0):]


def stretch(n, b):
    return np.sqrt(1 + b * n * n)


def tuning(x, fs, pitch):
    """Fundamental without stiffness and inharmonicity, from peaks of the spectrum."""
    seg = x[int(0.03 * fs):][: int(min(2.0, 200 / pitch) * fs)]
    size = 2 ** int(np.ceil(np.log2(8 * len(seg))))
    mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), size))
    f0, b, found = pitch, 0.0, []
    for n in range(1, 60):
        guess, reach = n * f0 * stretch(n, b), 0.25 * pitch if n > 3 else 0.03 * n * pitch
        if guess + pitch > min(9000, 0.45 * fs):
            break
        lo, hi = (int(round((guess + d) * size / fs)) for d in (-reach, reach))
        k = lo + np.argmax(mag[lo:hi])
        around = mag[max(k - int(0.6 * pitch * size / fs), 0): k + int(0.6 * pitch * size / fs)]
        if mag[k] < 8 * np.median(around):
            continue
        found.append((n, k * fs / size, mag[k]))
        if len(found) >= 3:
            ns, fs_, _ = np.array(found).T
            slope, icpt = np.polyfit(ns**2, (fs_ / ns) ** 2, 1)
            f0, b = np.sqrt(icpt), max(slope / icpt, 0)
    if len(found) >= 5:  # once more without the outliers
        ns, fs_, _ = np.array(found).T
        off = np.abs(fs_ / (ns * f0 * stretch(ns, b)) - 1)
        ns, fs_ = ns[off <= 3 * np.median(off)], fs_[off <= 3 * np.median(off)]
        slope, icpt = np.polyfit(ns**2, (fs_ / ns) ** 2, 1)
        f0, b = np.sqrt(icpt), max(slope / icpt, 0)
    return f0, b


def levels(x, fs, freqs, spacing):
    """Level in dB of each partial, every HOP seconds."""
    length = int(min(max(4 / spacing, 0.02), 0.2) * fs)
    win = np.hanning(length) / np.hanning(length).sum()
    starts = np.arange(0, len(x) - length, int(HOP * fs))
    turn = np.exp(-2j * np.pi * np.outer(np.arange(length), freqs) / fs) * win[:, None]
    out = [np.lib.stride_tricks.sliding_window_view(x, length)[s] @ turn for s in np.array_split(starts, max(len(starts) // 200, 1))]
    return 20 * np.log10(2 * np.abs(np.concatenate(out)) + 1e-12)


def two_stages(y):
    """Early and late decay in dB/s, and the late part's level at the start relative to the note's."""
    floor = np.median(y[-20:]) + 8
    t = np.arange(len(y)) * HOP
    top = np.argmax(y[:30])
    y, t = y[top:], t[top:] - t[top]
    if y[0] - floor < 25:
        return np.nan, np.nan, np.nan
    last = lambda db: np.nonzero(y > y[0] - db)[0][-1]
    end = np.nonzero(y > floor)[0][-1]
    a = max(last(8), 8)
    early = -np.polyfit(t[:a], y[:a], 1)[0]
    lo = last(20)
    hi = min(last(45), end)
    if hi - lo < 20:
        return early, np.nan, np.nan
    slope, icpt = np.polyfit(t[lo:hi], y[lo:hi], 1)
    return early, -slope, icpt - y[0]


def measure(x, fs, key):
    x = from_onset(x, fs)
    pitch = 440 * 2 ** ((key - 69) / 12)
    f0, b = tuning(x, fs, pitch)
    n = np.arange(1, 41)
    n = n[n * f0 * stretch(n, b) < 10_000]
    f = n * f0 * stretch(n, b)
    y = levels(x, fs, f, pitch)
    stages = np.array([two_stages(y[:, i]) for i in range(len(n))])
    return {"cents": 1200 * np.log2(f[0] / pitch), "b": b, "f": f, "y": y, "start": y[:15].max(0), "stages": stages}


def recording(name, layer=8):
    x, fs = soundfile.read(REFERENCE / "salamander" / f"{name}v{layer}.flac")
    return measure(x[:, 0], fs, key_of(name))


def model(name, velocity=VELOCITY[8]):
    fs, x = render(OUT / f"{name}-{velocity}.wav", "modal", key_of(name), velocity, 20)
    return measure(x, fs, key_of(name))


def low(m, column):
    """Median over the first five partials that could be measured."""
    v = m["stages"][:5, column]
    return np.median(v[~np.isnan(v)]) if np.any(~np.isnan(v)) else np.nan


def main():
    build()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        real, ours = (list(pool.map(f, SAMPLED)) for f in (recording, model))
    print("Recording and model: first partial against equal temperament in cents, B, and median over")
    print("partials 1 to 5 of early decay (dB/s), late decay (dB/s) and the late part's level (dB)")
    for name, r, m in zip(SAMPLED, real, ours):
        print(f"{name:4} {r['cents']:+6.1f} {m['cents']:+6.1f}   {r['b']:.2e} {m['b']:.2e}   "
              + "   ".join(f"{low(r, c):6.1f} {low(m, c):6.1f}" for c in range(3)))
    keys = [key_of(n) for n in SAMPLED]
    fig, axes = plt.subplots(5, 1, figsize=(9, 15), constrained_layout=True)
    for label, found, style in (("recording", real, "o-"), ("model", ours, "x--")):
        for ax, values, title in zip(axes, (
            [m["cents"] for m in found], [m["b"] for m in found], *([low(m, c) for m in found] for c in range(3)),
        ), ("tuning of the first partial (cents)", "inharmonicity B", "early decay (dB/s)", "late decay (dB/s)", "level of the late part (dB)")):
            ax.plot(keys, values, style, label=label, fillstyle="none")
            ax.set_title(title)
    for i in (1, 2, 3):
        axes[i].set_yscale("log")
    axes[0].legend()
    axes[-1].set_xlabel("MIDI key")
    fig.savefig(OUT / "parameters.png", dpi=100)

    shown = ["A0", "C2", "C4", "A5", "C7"]
    fig, axes = plt.subplots(5, 2, figsize=(13, 16), constrained_layout=True)
    for row, name in zip(axes, shown):
        for label, found in (("recording", real), ("model", ours)):
            m = found[SAMPLED.index(name)]
            row[0].plot(m["f"], m["start"] - m["start"].max(), "o-" if label == "recording" else "x--", fillstyle="none", label=label)
            t = np.arange(len(m["y"])) * HOP
            for i, color in zip((0, 1, 2), ("C0", "C1", "C2")):
                if i < m["y"].shape[1]:
                    row[1].plot(t, m["y"][:, i] - m["y"][:30, i].max(), color, ls="-" if label == "recording" else "--", lw=1)
        row[0].set(title=f"{name}: level of partials at the start (dB)", xscale="log")
        row[1].set(title=f"{name}: partials 1 to 3 over time, recording solid", ylim=(-70, 5), xlim=(0, 12))
    axes[0][0].legend()
    fig.savefig(OUT / "notes.png", dpi=90)


if __name__ == "__main__":
    main()
