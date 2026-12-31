"""Estimate the soundboard's gain against frequency from the Salamander recordings.

The level of a partial in a recording, less that of the model's force on the bridge, is the gain of
the soundboard, the room and the microphones, plus a constant per note. The velocity in the model that
goes with each layer of the recordings is fitted along: harder strikes are brighter, not only louder,
which tells the hammer from the soundboard.

Run from the repository root, after fetch_reference.py: .venv/bin/python analysis/soundboard.py
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile

from fetch_reference import OUT as REFERENCE
from fetch_reference import SAMPLED
from notes import NOTES, RENDER, build, render
from reference import from_onset, key_of, levels, stretch, tuning

OUT = Path("out/soundboard")
LAYERS = [1, 4, 8, 12, 16]
VELOCITIES = np.arange(11) / 10
KNOTS = np.geomspace(27, 12_000, 20)  # Hz
SOFT = 5  # dB from which on a deviation counts less


def start(x, fs, f, pitch):
    return levels(x[: fs // 2], fs, f, pitch)[:15].max(0)


def partials(f0, b):
    n = np.arange(1, 61)
    return n * f0 * stretch(n, b)


def measure(job):
    name, layer, table = job
    key = key_of(name)
    pitch = 440 * 2 ** ((key - 69) / 12)
    x, fs = soundfile.read(REFERENCE / "salamander" / f"{name}v{layer}.flac")
    noise = x[-int(0.6 * fs):]
    x = x[len(x) - len(from_onset(x.mean(1), fs)):][: 4 * fs].T
    few = key >= 93  # too few partials to measure inharmonicity
    f = partials(*(table[key] if few else tuning(x[0], fs, pitch)))
    f = f[f < KNOTS[-1]]
    if few:
        size = 2**20
        n = int(0.3 * fs)
        mag = np.abs(np.fft.rfft(x[0, :n] * np.hanning(n), size))
        lo, hi = ((f * r * size / fs).astype(int) for r in (0.985, 1.015))
        f = np.array([a + np.argmax(mag[a:b]) for a, b in zip(lo, hi)]) * fs / size
    power = np.mean([10 ** (start(c, fs, f, pitch) / 10) for c in x], 0)
    floor = np.max([levels(c, fs, f, pitch).max(0) for c in noise.T], 0)
    model = []
    for v in VELOCITIES:
        path = OUT / f"{name}-{layer}.wav"
        fs, y = render(path, "modal", key, v, 0.8, "bridge")
        path.unlink()
        g = partials(*(table[key] if few else tuning(y, fs, pitch)))[: len(f)]
        model.append(start(y, fs, g, pitch))
    model = np.array(model)
    level = 10 * np.log10(power)
    use = (model[5] > model[5].max() - 50) & (level > floor + 10)
    return {"note": SAMPLED.index(name), "layer": LAYERS.index(layer), "f": f[use], "level": level[use], "model": model[:, use]}


def design(d):
    """Weights of the gain's knots and of the notes' constants for each partial."""
    x = np.log(d["f"] / KNOTS[0]) / np.log(KNOTS[1] / KNOTS[0])
    x = np.clip(x, 0, len(KNOTS) - 1.001)
    i, rows = x.astype(int), np.arange(len(x))
    a = np.zeros((len(x), len(KNOTS) + len(SAMPLED)))
    a[rows, i], a[rows, i + 1] = 1 - (x - i), x - i
    a[:, len(KNOTS) + d["note"]] = 1
    return a


def fit(data, a, velocities):
    """Gain at the knots, constants per note, and deviations, by least squares that spares outliers."""
    y = np.concatenate([d["level"] - d["model"][velocities[d["layer"]]] for d in data])
    k = len(KNOTS)
    smooth = np.zeros((k - 2, a.shape[1]))
    for i in range(k - 2):
        smooth[i, i:i + 3] = 1.5, -3, 1.5
    small = 0.5 * np.eye(a.shape[1])[k:]
    w = np.ones(len(y))
    for _ in range(12):
        m = np.vstack([a * w[:, None], smooth, small])
        c = np.linalg.lstsq(m, np.concatenate([y * w, np.zeros(len(m) - len(y))]), rcond=None)[0]
        r = y - a @ c
        w = (1 + (r / SOFT) ** 2) ** -0.25
    return c[:k], c[k:], r


def cost(deviations):
    return np.mean(np.sqrt(1 + (deviations / SOFT) ** 2) - 1)


def main():
    build()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = subprocess.check_output([RENDER, "params"], text=True).split()[1:]
    table = {int(r[0]): (float(r[1]), float(r[2])) for r in (row.split(",") for row in rows)}
    jobs = [(n, layer, table) for n in SAMPLED for layer in (LAYERS if n in NOTES else [8])]
    with ProcessPoolExecutor(6) as pool:
        data = list(pool.map(measure, jobs))
    a = np.vstack([design(d) for d in data])
    best = None
    for middle in range(1, 9):
        v = [min(max(middle + d, 0), 10) for d in (-3, -2, 0, 2, 3)]
        for _ in range(3):
            for i in (0, 1, 3, 4):
                v[i] = min(range(11), key=lambda q: cost(fit(data, a, v[:i] + [q] + v[i + 1:])[2]))
        found = cost(fit(data, a, v)[2])
        print(f"layer 8 at velocity {VELOCITIES[middle]:.1f}: cost {found:.3f}")
        if best is None or found < best[0]:
            best = found, v
    gain, notes, r = fit(data, a, best[1])
    print("Velocity by layer:", {n: float(VELOCITIES[i]) for n, i in zip(LAYERS, best[1])})
    print(f"Deviation of partials: {np.sqrt(np.mean(r**2)):.1f} dB rms, {np.median(np.abs(r)):.1f} dB median")
    print("Gain in dB by Hz:", ", ".join(f"({f:.0f}, {g - gain.max():.1f})" for f, g in zip(KNOTS, gain)))
    print("Constant per note in dB:", ", ".join(f"{n} {c - np.median(notes):+.0f}" for n, c in zip(SAMPLED, notes)))


if __name__ == "__main__":
    main()
