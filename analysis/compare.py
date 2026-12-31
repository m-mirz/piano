"""Render both engines and measure them against the parameter table and each other.

Run from the repository root: .venv/bin/python analysis/compare.py
"""
import csv
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from scipy.io import wavfile

from partials import cents, measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTES = {"A0": 21, "C2": 36, "C4": 60, "A5": 81, "C7": 96}
VELOCITIES = {"soft": 0.2, "medium": 0.5, "hard": 1.0}
ENGINES = {"modal": "o", "commuted": "x"}
OUT = Path("out/compare")
RENDER = "target/release/render"


def play(name, engine, velocity, *contact_ms):
    """Render a note and return number, frequency, decay and amplitude of its partials."""
    label = "click" if contact_ms else velocity
    path = OUT / f"{name}-{engine}-{label}.wav"
    cmd = [RENDER, engine, str(NOTES[name]), str(VELOCITIES[velocity]), "8", str(path), *contact_ms]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    fs, x = wavfile.read(path)
    rows, _, _ = measure(x[:, 0].astype(float), fs, 440 * 2 ** ((NOTES[name] - 69) / 12))
    return np.array(rows).T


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
            if not c[0] < c[1] < c[2]:
                passed = False
                print(f"{name} {engine}: not brighter with velocity  FAIL")
    return passed


def main():
    subprocess.run(["cargo", "build", "--release", "-q"], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table = subprocess.run([RENDER, "params"], check=True, capture_output=True, text=True).stdout
    params = {int(r["key"]): {k: float(v) for k, v in r.items()} for r in csv.DictReader(table.splitlines())}
    with ProcessPoolExecutor(6) as pool:
        clicks = {(n, e): pool.submit(play, n, e, "hard", "0.1") for n in NOTES for e in ENGINES}
        strikes = {(n, e, v): pool.submit(play, n, e, v) for n in NOTES for e in ENGINES for v in VELOCITIES}
        passed = check_strings(params, clicks) & check_hammer(params, strikes)
    raise SystemExit(not passed)


if __name__ == "__main__":
    main()
