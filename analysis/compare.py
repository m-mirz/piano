"""M1 check: render both engines and measure them against the parameter table.

Run from the repository root: .venv/bin/python analysis/compare.py
"""
import csv
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from scipy.io import wavfile

from partials import cents, measure

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NOTES = {"A0": 21, "C2": 36, "C4": 60, "A5": 81, "C7": 96}
OUT = Path("out/m1")
RENDER = "target/release/render"

subprocess.run(["cargo", "build", "--release", "-q"], check=True)
OUT.mkdir(parents=True, exist_ok=True)
table = subprocess.run([RENDER, "params"], check=True, capture_output=True, text=True).stdout
params = {int(r["key"]): {k: float(v) for k, v in r.items()} for r in csv.DictReader(table.splitlines())}

fig, axes = plt.subplots(len(NOTES), 1, figsize=(9, 13), constrained_layout=True)
failed = False
for ax, (name, key) in zip(axes, NOTES.items()):
    p = params[key]
    amps = {}
    for engine, marker in (("modal", "o"), ("commuted", "x")):
        # One file to listen to, and one with a click-like strike to measure.
        cmd = [RENDER, engine, str(key), "0.8", "8"]
        subprocess.run([*cmd, str(OUT / f"{name}-{engine}.wav")], check=True, stdout=subprocess.DEVNULL)
        path = OUT / f"{name}-{engine}-click.wav"
        subprocess.run([*cmd, str(path), "0.1"], check=True, stdout=subprocess.DEVNULL)
        fs, x = wavfile.read(path)
        rows, _, _ = measure(x[:, 0].astype(float), fs, 440 * 2 ** ((key - 69) / 12))
        n, f, d, a = np.array(rows).T
        want_f = n * p["f0"] * np.sqrt(1 + p["b"] * n**2)
        want_d = p["loss_const"] + p["loss_quad"] * want_f**2
        c, e = cents(f, want_f), d / want_d - 1
        total = int(np.sum(np.arange(1, 400) * p["f0"] * np.sqrt(1 + p["b"] * np.arange(1, 400) ** 2) < 10_000))
        ok = len(n) >= 0.75 * total and abs(c[0]) < 1 and np.abs(c).max() < 3 and np.abs(e).max() < 0.10
        failed |= not ok
        amps[engine] = dict(zip(n.astype(int), a))
        print(f"{name} {engine:9} {len(n):3}/{total} partials  f1 {c[0]:+.3f} c  worst {np.abs(c).max():.3f} c  "
              f"decay {np.abs(e).max():6.2%} (n={int(n[np.abs(e).argmax()])})  {'ok' if ok else 'FAIL'}")
        ax.plot(f, 20 * np.log10(a), marker, fillstyle="none", label=engine)
    both = sorted(amps["modal"].keys() & amps["commuted"].keys())
    db = np.array([20 * np.log10(amps["commuted"][k] / amps["modal"][k]) for k in both])
    hz = np.array([k * p["f0"] * np.sqrt(1 + p["b"] * k * k) for k in both])
    for lo, hi in ((0, 2000), (2000, 5000), (5000, 10000)):
        sel = db[(hz >= lo) & (hz < hi)]
        if len(sel):
            print(f"   level difference {lo:5}-{hi:<5} Hz: median {np.median(np.abs(sel)):.2f} dB, max {np.abs(sel).max():.2f} dB")
    ax.set(title=name, ylabel="level (dB)", xscale="log")
    ax.legend()
axes[-1].set_xlabel("frequency (Hz)")
fig.savefig(OUT / "partials.png", dpi=110)
raise SystemExit(failed)
