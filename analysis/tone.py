"""Fit the hammers' felt and the soundboard's gain to the Salamander recordings.

The level of a partial is the hammer's force at its frequency, what the string makes of it, and the
gain of the soundboard, the room and the microphones, plus a constant per note that is kept small.
Harder strikes are brighter, not only louder, which tells the hammer from the soundboard. Single
partials may be far off, as the soundboard's modes are not known, but the level of a note may not. Fitted are
the felt's stiffness at four keys, its exponent at both ends of the keyboard, its relaxation and the hammer's speed for each layer
of the recordings. Hammer masses are the published ones.

Run from the repository root, after fetch_reference.py: .venv/bin/python analysis/tone.py
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
from scipy.optimize import least_squares

from fetch_reference import LAYERED, LAYERS, SAMPLED
from fetch_reference import OUT as REFERENCE
from notes import RENDER, build, render
from reference import from_onset, key_of, levels, stretch, tuning

OUT = Path("out/tone")
KNOTS = np.geomspace(27, 12_000, 20)  # Hz
SOFT = 5  # dB from which on a deviation counts less
KEYS = [21, 50, 80, 108]
# Plausible hammer speeds by layer in m/s, which the fit is drawn to.
SPEEDS = np.array([0.5, 0.9, 1.6, 2.8, 5.0])
# Force in N of the whole hammer at half a millimetre of compression, exponent at the lowest and
# highest key, share of the published relaxation, speeds.
START = np.concatenate([np.log([6, 16, 86, 1000]), [2.5, 2.5, np.log(0.3)], np.log(SPEEDS)])
STEP = 5e-4
# Longest contact from C5 up, in periods.
LONGEST = 1.35


def start(x, fs, f, pitch):
    return levels(x[: fs // 2], fs, f, pitch)[:15].max(0)


def partials(f0, b):
    n = np.arange(1, 61)
    return n * f0 * stretch(n, b)


def measure(job):
    """Levels of partials in a recording, and in the model's bridge force at velocity 0.5."""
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
    level = 10 * np.log10(np.mean([10 ** (start(c, fs, f, pitch) / 10) for c in x], 0))
    floor = np.max([levels(c, fs, f, pitch).max(0) for c in noise.T], 0)
    path = OUT / f"{name}-{layer}.wav"
    fs, y = render(path, "modal", key, 0.5, 0.8, "bridge")
    path.unlink()
    model = start(y, fs, partials(*(table[key] if few else tuning(y, fs, pitch)))[: len(f)], pitch)
    use = (model > model.max() - 50) & (level > floor + 10)
    return {"key": key, "note": SAMPLED.index(name), "layer": LAYERS.index(layer), "n": np.nonzero(use)[0],
            "f": f[use], "level": level[use], "model": model[use]}


def design(d):
    """Weights of the gain's knots and of the notes' constants for each partial."""
    x = np.log(d["f"] / KNOTS[0]) / np.log(KNOTS[1] / KNOTS[0])
    x = np.clip(x, 0, len(KNOTS) - 1.001)
    i, rows = x.astype(int), np.arange(len(x))
    a = np.zeros((len(x), len(KNOTS) + len(SAMPLED)))
    a[rows, i], a[rows, i + 1] = 1 - (x - i), x - i
    a[:, len(KNOTS) + d["note"]] = 1
    return a


def strikes(rows):
    """Contact time in ms and level of the force at each partial, for the given hammers."""
    text = "\n".join(" ".join(repr(float(v)) for v in row) for row in rows)
    out = subprocess.run([RENDER, "strikes"], input=text, text=True, capture_output=True, check=True).stdout
    return np.array([line.split() for line in out.splitlines()], float)


class Fit:
    def __init__(self, data):
        self.data = data
        self.a = np.vstack([design(d) for d in data])
        self.keys = np.array([d["key"] for d in data])
        self.layers = np.array([d["layer"] for d in data])
        n = self.keys - 20.0
        self.mass = 1e-3 * (11.074 - 0.074 * n + 1e-4 * n * n)
        self.relaxation = 1e-6 * np.maximum(248 + 1.83 * n - 0.055 * n * n, 0)
        # What the string makes of the force does not depend on the hammer.
        now = strikes([(k, 0.5) for k in self.keys])
        self.string = [d["model"] - f[1:][d["n"]] for d, f in zip(data, now)]

    def hammers(self, t):
        force = np.exp(np.interp(self.keys, KEYS, t[:4]))
        speed = np.exp(t[7:])[self.layers]
        exponent = np.interp(self.keys, [21, 108], t[4:6])
        return strikes(np.stack([self.keys, speed, force * STEP**-exponent, exponent,
                                 self.relaxation * np.exp(t[6]), self.mass], 1))

    def gain(self, t, force=None):
        """Gain at the knots, constants per note, and deviations, sparing outliers."""
        force = self.hammers(t) if force is None else force
        y = np.concatenate([d["level"] - s - f[1:][d["n"]] for d, s, f in zip(self.data, self.string, force)])
        k = len(KNOTS)
        smooth = np.zeros((k - 2, self.a.shape[1]))
        for i in range(k - 2):
            smooth[i, i:i + 3] = 1.5, -3, 1.5
        small = 2 * np.eye(self.a.shape[1])[k:]
        w = np.ones(len(y))
        for _ in range(8):
            m = np.vstack([self.a * w[:, None], smooth, small])
            c = np.linalg.lstsq(m, np.concatenate([y * w, np.zeros(len(m) - len(y))]), rcond=None)[0]
            r = y - self.a @ c
            w = (1 + (r / SOFT) ** 2) ** -0.25
        return c[:k], c[k:], r

    def loudness(self, r):
        """Deviation of each recording's level as a whole, given those of its partials."""
        ends = np.cumsum([len(d["f"]) for d in self.data])[:-1]
        return np.array([10 * np.log10(np.sum(10 ** (d["level"] / 10)) / np.sum(10 ** ((d["level"] - e) / 10)))
                         for d, e in zip(self.data, np.split(r, ends))])

    def deviations(self, t):
        force = self.hammers(t)
        _, notes, r = self.gain(t, force)
        # A hammer that stays for 1.5 periods cancels the fundamental, and harder strikes would be
        # softer. The recordings get louder with every layer.
        periods = 1e-3 * force[:, 0] * 440 * 2 ** ((self.keys - 69) / 12)
        long = np.where(self.keys >= 72, np.maximum(periods - LONGEST, 0) / 0.05, 0)
        spared = np.sign(r) * SOFT * np.sqrt(2 * (np.sqrt(1 + (r / SOFT) ** 2) - 1))
        away = (t - START) / np.concatenate([np.full(4, 1.5), [0.5, 0.5, 1.0], np.full(5, 0.3)])
        return np.concatenate([spared / 6, self.loudness(r) / 2, notes / 3, long, away])


def main():
    build()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = subprocess.check_output([RENDER, "params"], text=True).split()[1:]
    table = {int(r[0]): (float(r[1]), float(r[2])) for r in (row.split(",") for row in rows)}
    jobs = [(n, layer, table) for n in SAMPLED for layer in (LAYERS if n in LAYERED else [8])]
    with ProcessPoolExecutor(6) as pool:
        fit = Fit([d for d in pool.map(measure, jobs) if len(d["f"])])
    found = min(
        (least_squares(fit.deviations, START + d, diff_step=0.03, x_scale=np.r_[np.ones(7), np.full(5, 0.5)], max_nfev=40)
         for d in (0, np.r_[1, 1, 1, 0.7, 0.2, 0.2, 0, np.full(5, -0.3)], np.r_[-0.7, -0.7, -0.5, -0.7, -0.2, -0.4, 0, np.full(5, 0.3)])),
        key=lambda q: q.cost)
    t = found.x
    gain, notes, r = fit.gain(t)
    print("Force at half a millimetre in N:", ", ".join(f"({k}, {v:.1f})" for k, v in zip(KEYS, np.exp(t[:4]))))
    print(f"Exponent {t[4]:.2f} to {t[5]:.2f}, {np.exp(t[6]):.2f} of the published relaxation")
    print("Speed in m/s by layer:", ", ".join(f"{n}: {v:.2f}" for n, v in zip(LAYERS, np.exp(t[7:]))))
    print(f"Deviation of partials: {np.sqrt(np.mean(r**2)):.1f} dB rms, {np.median(np.abs(r)):.1f} dB median")
    loud = fit.loudness(r)
    print("Deviation of loudness in dB rms by layer:", ", ".join(
        f"{n}: {np.sqrt(np.mean(loud[fit.layers == i] ** 2)):.1f}" for i, n in enumerate(LAYERS)))
    print("Gain in dB by Hz:", ", ".join(f"({f:.0f}, {g - gain.max():.1f})" for f, g in zip(KNOTS, gain)))
    print("Constant per note in dB:", ", ".join(f"{n} {c:+.0f}" for n, c in zip(SAMPLED, notes)))
    print("Contact in ms at layer 8:", ", ".join(
        f"{SAMPLED[d['note']]} {h[0]:.2f}" for d, h in zip(fit.data, fit.hammers(t)) if d["layer"] == 2 and d["key"] % 12 == 0))


if __name__ == "__main__":
    main()
