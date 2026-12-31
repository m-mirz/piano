"""Render both engines and measure them against the parameter table and each other.

Run from the repository root: .venv/bin/python analysis/compare.py
"""
import csv
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import fftconvolve

from notes import ENGINES, NOTES, RENDER, VELOCITIES, build, render
from partials import cents, measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEYS = range(21, 109)
OUT = Path("out/compare")


def play(name, engine, velocity, mode):
    """Render a single string and return number, frequency, decay and amplitude of its partials."""
    label = velocity if mode == "string" else "click"
    fs, x = render(OUT / f"{name}-{engine}-{label}.wav", engine, NOTES[name], VELOCITIES[velocity], 8, mode)
    rows, _, _ = measure(x, fs, 440 * 2 ** ((NOTES[name] - 69) / 12))
    return np.array(rows).T


def play_full(name, engine):
    """Render all strings with the soundboard. Return the first partial's level over time in dB,
    and the level of the first two seconds in octave bands from 62 Hz."""
    fs, x = render(OUT / f"{name}-{engine}-full.wav", engine, NOTES[name], VELOCITIES["medium"], 20)
    f = 440 * 2 ** ((NOTES[name] - 69) / 12)
    win = np.hanning(int(6 * fs / f))
    base = fftconvolve(x * np.exp(-2j * np.pi * f / fs * np.arange(len(x))), win / win.sum(), "valid")
    power = np.abs(np.fft.rfft(x[: 2 * fs])) ** 2
    hz = np.fft.rfftfreq(2 * fs, 1 / fs)
    bands = [power[(hz >= lo) & (hz < 2 * lo)].sum() for lo in 62.5 * 2.0 ** np.arange(8)]
    step = fs // 100
    return 20 * np.log10(2 * np.abs(base[::step]) + 1e-12), 10 * np.log10(np.array(bands) + 1e-30)


def partial(p, n):
    return n * p["f0"] * np.sqrt(1 + p["b"] * n**2)


def level_difference(p, modal, commuted):
    """Frequency and level difference in dB of the partials found in both."""
    n, i, j = np.intersect1d(modal[0], commuted[0], return_indices=True)
    return partial(p, n), np.abs(20 * np.log10(commuted[3][j] / modal[3][i]))


def check_strings(params, clicks):
    """A click-like strike, the same for both engines, shows the strings alone."""
    fig, axes = plt.subplots(len(NOTES), 1, figsize=(9, 13), constrained_layout=True)
    passed = True
    for ax, (name, key) in zip(axes, NOTES.items()):
        p = params[key]
        for engine, marker in ENGINES.items():
            n, f, d, a = clicks[name, engine].result()
            want_f = partial(p, n)
            want_d = p["loss_const"] + p["loss_quad"] * want_f**2
            c, e = cents(f, want_f), d / want_d - 1
            total = int(np.sum(partial(p, np.arange(1, 400)) < 10_000))
            ok = len(n) >= 0.75 * total and abs(c[0]) < 1 and np.abs(c).max() < 3 and np.abs(e).max() < 0.10
            passed &= ok
            print(f"{name} {engine:9} {len(n):3}/{total} partials  f1 {c[0]:+.3f} c  worst {np.abs(c).max():.3f} c  "
                  f"decay {np.abs(e).max():6.2%} (n={int(n[np.abs(e).argmax()])})  {'ok' if ok else 'FAIL'}", flush=True)
            ax.plot(f, 20 * np.log10(a), marker, fillstyle="none", label=engine)
        hz, db = level_difference(p, *(clicks[name, e].result() for e in ENGINES))
        print(f"   level difference up to 10 kHz: median {np.median(db):.2f} dB, max {db.max():.2f} dB", flush=True)
        ax.set(title=name, ylabel="level (dB)", xscale="log")
        ax.legend()
    axes[-1].set_xlabel("frequency (Hz)")
    fig.savefig(OUT / "partials.png", dpi=110)
    return passed


def check_hammer(params, strikes):
    """Levels up to 5 kHz of commuted against modal, and brightness against velocity."""
    print("\nWith the hammer, up to 5 kHz")
    passed = True
    for name, key in NOTES.items():
        centroids = {engine: [] for engine in ENGINES}
        for velocity in VELOCITIES:
            found = {engine: strikes[name, engine, velocity].result() for engine in ENGINES}
            for engine, (_, f, _, a) in found.items():
                centroids[engine].append(np.sum(f * a**2) / np.sum(a**2))
            hz, db = level_difference(params[key], *found.values())
            db = db[hz < 5000]
            ok = np.median(db) < 3
            passed &= ok
            print(f"{name} {velocity:6}  level difference f1 {db[0]:.2f} dB, median {np.median(db):.2f} dB, "
                  f"max {db.max():5.2f} dB  centroid {centroids['modal'][-1]:4.0f} and "
                  f"{centroids['commuted'][-1]:4.0f} Hz  {'ok' if ok else 'FAIL'}", flush=True)
        for engine, c in centroids.items():
            # On C7 the hammer stays for about a period, and nulls of its spectrum pass over the partials.
            if name != "C7" and not c[0] < c[1] < c[2]:
                passed = False
                print(f"{name} {engine}: not brighter with velocity  FAIL")
    return passed


def loudness_difference(key, velocity):
    """Commuted against modal in dB over the first three seconds of a full note."""
    rms = [np.sqrt(np.mean(render(OUT / f"key{key}-{e}-{velocity}.wav", e, key, VELOCITIES[velocity], 3)[1] ** 2)) for e in ENGINES]
    return 20 * np.log10(rms[1] / rms[0])


def check_all_keys(loudness):
    print("\nLoudness of commuted against modal on all keys")
    passed = True
    for velocity in ("soft", "hard"):
        db = {key: loudness[key, velocity].result() for key in KEYS}
        worst = max(db, key=lambda k: abs(db[k]))
        ok = abs(db[worst]) < 2
        passed &= ok
        print(f"{velocity}: median {np.median(np.abs(list(db.values()))):.2f} dB, worst {db[worst]:+.2f} dB at key {worst}  "
              f"{'ok' if ok else 'FAIL'}", flush=True)
    return passed


def rates(level):
    """Decay in dB/s over the first 10 dB, and from 25 to 45 dB below the start."""
    level = level[10:]  # the soundboard's own response is over after 0.1 s
    t = np.arange(len(level)) / 100
    # Beats make the level rise and fall; this is the time after which it stays below.
    below = lambda db: np.nonzero(level > level[0] - db)[0][-1]
    if below(45) == len(level) - 1:
        return None
    slope = lambda a, b: -np.polyfit(t[a : b + 1], level[a : b + 1], 1)[0]
    return slope(0, max(below(10), 2)), slope(below(25), below(45))


def check_full(full):
    """All strings with the soundboard: fast decay followed by slow decay."""
    print("\nFull notes, medium velocity")
    fig, axes = plt.subplots(len(NOTES), 1, figsize=(9, 13), constrained_layout=True)
    passed = True
    for ax, (name, key) in zip(axes, NOTES.items()):
        level, bands = zip(*(full[name, engine].result() for engine in ENGINES))
        for engine, y in zip(ENGINES, level):
            ax.plot(np.arange(len(y)) / 100, y, label=engine, ls="-" if engine == "modal" else "--")
            found = rates(y)
            if found is None:
                print(f"{name} {engine:9} first partial falls less than 45 dB in 20 s: not judged")
                continue
            # The lowest notes have a single string, which has one rate.
            ok = key < 31 or found[0] > 1.5 * found[1]
            passed &= ok
            print(f"{name} {engine:9} first partial decays by {found[0]:5.1f}, then {found[1]:5.1f} dB/s  {'ok' if ok else 'FAIL'}")
        near = (level[0] > level[0].max() - 40) & (np.arange(len(level[0])) >= 2)
        loud = bands[0] > bands[0].max() - 60
        print(f"   engines differ by {np.abs(level[0] - level[1])[near].max():.2f} dB in the first partial's first 40 dB, "
              f"by octave: {' '.join(f'{d:+.1f}' if l else '-' for d, l in zip(bands[1] - bands[0], loud))} dB", flush=True)
        ax.set(title=f"{name}, first partial", ylabel="level (dB)", ylim=(level[0].max() - 80, level[0].max() + 5))
        ax.legend()
    axes[-1].set_xlabel("time (s)")
    fig.savefig(OUT / "decay.png", dpi=110)
    return passed


def main():
    build()
    OUT.mkdir(parents=True, exist_ok=True)
    table = subprocess.run([RENDER, "params"], check=True, capture_output=True, text=True).stdout
    params = {int(r["key"]): {k: float(v) for k, v in r.items()} for r in csv.DictReader(table.splitlines())}
    with ProcessPoolExecutor(6) as pool:
        full = {(n, e): pool.submit(play_full, n, e) for n in NOTES for e in ENGINES}
        clicks = {(n, e): pool.submit(play, n, e, "hard", "0.1") for n in NOTES for e in ENGINES}
        strikes = {(n, e, v): pool.submit(play, n, e, v, "string") for n in NOTES for e in ENGINES for v in VELOCITIES}
        loudness = {(k, v): pool.submit(loudness_difference, k, v) for k in KEYS for v in ("soft", "hard")}
        passed = check_all_keys(loudness) & check_full(full) & check_strings(params, clicks) & check_hammer(params, strikes)
    raise SystemExit(not passed)


if __name__ == "__main__":
    main()
