"""Fit the hammers' felt and the soundboard's gain to the Salamander recordings.

The level of a partial is the hammer's force at its frequency, what the string makes of it, and the
gain of the soundboard, the room and the microphones, plus a constant per note that is kept small.
Harder strikes are brighter, not only louder, which tells the hammer from the soundboard. Single
partials may be far off, as the soundboard's modes are not known, but the level of a note may not. Fitted are
the felt's stiffness at four keys, its exponent, relaxation and the compression from which it gets hard
at three, and the hammer's speed for each layer of the recordings. Hammer masses are the published ones.

How much a partial grows from one layer to another depends neither on the soundboard nor on the
microphones. So it counts on its own too, or errors of the gain would hide those of the hammer.

Treble notes have few partials, so they count little among the others. With `treble`, the script holds the
gain, the speeds and the felt up to E4 as the engines have them, and fits the felt above. Each recording then
counts about the same, and the level of a note may not be off either. The exponent stays as at E4, as quite
different ones fit about as well. The rest is searched globally, as it has many local solutions.

Run from the repository root, after fetch_reference.py: .venv/bin/python analysis/tone.py [treble]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import itertools
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
from scipy.optimize import differential_evolution, least_squares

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
# Force in N of the whole hammer at STEP, were it not for the hardening, at KEYS. Exponent, share of the
# published relaxation and hardening in m at ENDS. Speeds.
ENDS = [21, 64, 108]
STEP = 2e-4
START = np.concatenate([np.log([0.46, 1.2, 6.6, 77]), np.full(3, 2.8), np.log(np.full(3, 0.3)),
                        np.log([6e-4, 4e-4, 2e-4]), np.log(SPEEDS)])
WIDTH = np.concatenate([np.full(4, 1.5), np.full(3, 0.5), np.ones(6), np.full(5, 0.3)])
# Longest contact from C5 up, in periods.
LONGEST = 1.35

# What the fit of the treble holds: gain in dB at KNOTS, speeds, and the felt as above at the keys given.
GAIN = np.array([-23.0, -20.9, -17.2, -8.4, -0.6, 0.0, -2.2, -5.9, -7.8, -7.4,
                 -6.8, -7.2, -6.2, -6.3, -8.6, -10.0, -13.9, -16.7, -22.5, -32.7])
HELD_SPEEDS = np.array([0.46, 1.02, 1.53, 2.21, 3.83])
HELD_FORCE = [21, 50, 64], np.log([0.334, 1.08, 1.94])
HELD_EXPONENT = [21, 64], [1.81, 2.26]
HELD_FELT = [21, 64], np.log([[0.254, 0.234], [0.495e-3, 0.277e-3]])
# Where the treble is fitted. Bounds, and typical relaxation and hardening, which the fit is drawn to.
TREBLE = [84, 108]
TREBLE_BOUNDS = np.log([(1, 30), (4, 400), (0.005, 1), (0.005, 1), (5e-5, 1e-3), (5e-5, 1e-3)])
TREBLE_START = np.log([0.06, 0.06, 2e-4, 2e-4])
# Soft strikes stay longer than LONGEST allows, or they are too bright.
TREBLE_LONGEST = 1.8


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
        # Partials of the same note in layer 8 and in another: indices of the recordings, number of
        # the partial, growth.
        medium = LAYERS.index(8)
        pairs = []
        for i, d in enumerate(data):
            for j, e in enumerate(data):
                if d["key"] == e["key"] and e["layer"] == medium != d["layer"]:
                    level = dict(zip(e["n"], e["level"]))
                    pairs += [(i, j, n, x - level[n]) for n, x in zip(d["n"], d["level"]) if n in level]
        i, j, n, growth = zip(*pairs)
        self.pairs = np.array(i), np.array(j), np.array(n), np.array(growth)

    def hammers(self, t):
        force = np.exp(np.interp(self.keys, KEYS, t[:4]))
        exponent, relaxation, hardening = (np.interp(self.keys, ENDS, t[i:i + 3]) for i in (4, 7, 10))
        speed = np.exp(t[13:])[self.layers]
        return strikes(np.stack([self.keys, speed, force * STEP**-exponent, exponent, np.exp(hardening),
                                 self.relaxation * np.exp(relaxation), self.mass], 1))

    def growth(self, force):
        """How much more the partials grow between layers in the model than in the recordings."""
        i, j, n, growth = self.pairs
        return force[i, 1 + n] - force[j, 1 + n] - growth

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

    def too_long(self, force, longest):
        # A hammer that stays for 1.5 periods cancels the fundamental, and harder strikes would be
        # softer. The recordings get louder with every layer.
        periods = 1e-3 * force[:, 0] * 440 * 2 ** ((self.keys - 69) / 12)
        return np.where(self.keys >= 72, np.maximum(periods - longest, 0) / 0.05, 0)

    def deviations(self, t):
        force = self.hammers(t)
        _, notes, r = self.gain(t, force)
        away = (t - START) / WIDTH
        return np.concatenate([spare(r) / 6, spare(np.clip(self.growth(force), -60, 60)) / 4, self.loudness(r) / 2,
                               notes / 3, self.too_long(force, LONGEST), away])


def spare(r):
    return np.sign(r) * SOFT * np.sqrt(2 * (np.sqrt(1 + (r / SOFT) ** 2) - 1))


class Treble(Fit):
    """The felt above E4, with all else held."""

    def __init__(self, data):
        super().__init__(data)
        sizes = np.array([len(d["f"]) for d in data])
        self.owner = np.repeat(np.arange(len(data)), sizes)
        pairs = np.bincount(self.pairs[0], minlength=len(data))
        # Makes up for the number of partials, but not without limit.
        def even(n):
            return np.sqrt(np.clip(n[n > 0].mean() / np.maximum(n, 1), 0, 6))

        self.weight, self.pair_weight = even(sizes)[self.owner], even(pairs)[self.pairs[0]]
        self.high = np.nonzero(self.keys > HELD_FELT[0][-1])[0]
        self.force = strikes([(d["key"], d["layer"] / 4 or 1 / 16) for d in data])
        self.level = np.median(self.residual(self.force)[self.keys[self.owner] <= HELD_FELT[0][-1]])

    def residual(self, force):
        y = np.concatenate([d["level"] - s - f[1:][d["n"]] for d, s, f in zip(self.data, self.string, force)])
        return y - self.a[:, :len(KNOTS)] @ GAIN

    def hammers(self, t):
        t, i = t.reshape(3, -1), self.high
        keys = self.keys[i]
        force = np.exp(np.interp(keys, HELD_FORCE[0] + TREBLE, np.concatenate([HELD_FORCE[1], t[0]])))
        exponent = np.interp(keys, *HELD_EXPONENT)
        relaxation, hardening = (np.exp(np.interp(keys, HELD_FELT[0] + TREBLE, np.concatenate([held, new])))
                                 for held, new in zip(HELD_FELT[1], t[1:]))
        out = self.force.copy()
        out[i] = strikes(np.stack([keys, HELD_SPEEDS[self.layers[i]], force * STEP**-exponent, exponent, hardening,
                                   self.relaxation[i] * relaxation, self.mass[i]], 1))
        return out

    def cost(self, t):
        force = self.hammers(t)
        r = self.residual(force) - self.level
        growth = spare(np.clip(self.growth(force), -60, 60))
        return 0.5 * np.sum(np.concatenate([self.weight * spare(r) / 6, self.pair_weight * growth / 4,
                                            self.loudness(r) / 2, self.too_long(force, TREBLE_LONGEST),
                                            t[2:] - TREBLE_START]) ** 2)


def treble(data):
    found = differential_evolution(Treble(data).cost, TREBLE_BOUNDS, popsize=10, maxiter=70, tol=1e-3, polish=False, rng=0)
    force, relaxation, hardening = np.exp(found.x).reshape(3, -1)
    for name, values in ((f"Force at {1e3 * STEP:g} mm in N", force), ("Share of the published relaxation", relaxation),
                         ("Hardening in mm", 1e3 * hardening)):
        print(f"{name}:", ", ".join(f"({k}, {v:.3g})" for k, v in zip(TREBLE, values)))
    print(f"Cost: {found.fun:.0f}")


def main():
    build()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = subprocess.check_output([RENDER, "params"], text=True).split()[1:]
    table = {int(r[0]): (float(r[1]), float(r[2])) for r in (row.split(",") for row in rows)}
    jobs = [(n, layer, table) for n in SAMPLED for layer in (LAYERS if n in LAYERED else [8])]
    with ProcessPoolExecutor(6) as pool:
        data = [d for d in pool.map(measure, jobs) if len(d["f"])]
    if sys.argv[1:] == ["treble"]:
        return treble(data)
    fit = Fit(data)
    ends = [np.zeros(len(START)) for _ in range(3)]
    ends[1][:4] = 0.7
    ends[2][:4] = -0.7
    scale = np.where(np.arange(len(START)) < 13, 1, 0.5)
    found = min((least_squares(fit.deviations, START + d, diff_step=0.03, x_scale=scale, max_nfev=50) for d in ends),
                key=lambda q: q.cost)
    t = found.x
    gain, notes, r = fit.gain(t)
    print(f"Force at {1e3 * STEP:g} mm in N:", ", ".join(f"({k}, {v:.3g})" for k, v in zip(KEYS, np.exp(t[:4]))))
    for name, values in (("Exponent", t[4:7]), ("Share of the published relaxation", np.exp(t[7:10])),
                         ("Hardening in mm", 1e3 * np.exp(t[10:13]))):
        print(f"{name}:", ", ".join(f"({k}, {v:.3g})" for k, v in zip(ENDS, values)))
    print("Speed in m/s by layer:", ", ".join(f"{n}: {v:.2f}" for n, v in zip(LAYERS, np.exp(t[13:]))))
    print(f"Deviation of partials: {np.sqrt(np.mean(r**2)):.1f} dB rms, {np.median(np.abs(r)):.1f} dB median")
    loud = fit.loudness(r)
    print("Deviation of loudness in dB rms by layer:", ", ".join(
        f"{n}: {np.sqrt(np.mean(loud[fit.layers == i] ** 2)):.1f}" for i, n in enumerate(LAYERS)))
    grown = fit.growth(fit.hammers(t))
    i, _, n, _ = fit.pairs
    f = np.array([fit.data[a]["f"][fit.data[a]["n"] == b][0] for a, b in zip(i, n)])
    hard = fit.layers[i] == len(LAYERS) - 1
    print("Growth from layer 8 to 16, model less recording, median dB by kHz:", ", ".join(
        f"{lo / 1000:g}-{hi / 1000:g}: {np.median(grown[hard & (f >= lo) & (f < hi)]):+.1f}"
        for lo, hi in itertools.pairwise((0, 1000, 2000, 3500, 5000, 7000, 12000))))
    print("Gain in dB by Hz:", ", ".join(f"({f:.0f}, {g - gain.max():.1f})" for f, g in zip(KNOTS, gain)))
    print("Constant per note in dB:", ", ".join(f"{n} {c:+.0f}" for n, c in zip(SAMPLED, notes)))
    print("Contact in ms at layer 8:", ", ".join(
        f"{SAMPLED[d['note']]} {h[0]:.2f}" for d, h in zip(fit.data, fit.hammers(t)) if d["layer"] == 2 and d["key"] % 12 == 0))


if __name__ == "__main__":
    main()
