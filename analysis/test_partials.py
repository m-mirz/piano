"""Checks the measurement on synthetic tones with known answers."""
import numpy as np

from partials import cents, measure

FS = 48_000


def check(f0, b, d0, d1):
    t = np.arange(int(6 * FS)) / FS
    n = np.arange(1, 200)
    f = n * f0 * np.sqrt(1 + b * n**2)
    n, f = n[f < 15_000], f[f < 15_000]
    x = sum(np.exp(-(d0 + d1 * fi**2) * t) * np.sin(2 * np.pi * fi * t) / ni for ni, fi in zip(n, f))
    rows, f0_est, b_est = measure(x, FS, f0 * 1.003)
    ferr = max(abs(cents(r[1], f[r[0] - 1])) for r in rows)
    derr = max(abs(r[2] / (d0 + d1 * f[r[0] - 1] ** 2) - 1) for r in rows)
    aerr = max(abs(r[3] * r[0] - 1) for r in rows)
    print(f"f0 {f0:7.1f}: {len(rows)} partials, B {b_est:.3e} (true {b:.3e}), "
          f"worst {ferr:.3f} cents, decay {derr:.2%}, amplitude {aerr:.2%}")
    assert len(rows) == np.sum(f < 10_000)
    assert abs(cents(f0_est, f0)) < 0.1 and abs(b_est / b - 1) < 0.01
    assert ferr < 0.1 and derr < 0.02 and aerr < 0.02


check(27.5, 5e-4, 0.15, 1.2e-7)
check(261.0, 3.4e-4, 1.1, 1e-7)
check(2080.0, 8.7e-3, 9.0, 5.8e-7)
print("ok")
