"""Measure the time from a key's thud to its sound with a microphone.

Start the live program in its test mode, `live test -16 11`, in which every key plays the same short
sweep. Put the microphone next to the keyboard and the loudspeaker, run this from the repository
root and strike any key hard once a second: .venv/bin/python analysis/latency.py
It records 20 seconds. The argument is a recording to measure instead, or another ALSA device than
the webcam. Speakerphones do not work: they filter out what is not speech.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import butter, fftconvolve, hilbert, sosfiltfilt

OUT = Path("out/latency.wav")
SECONDS, FROM, TO = 0.03, 3000, 7000  # of the sweep, as in crates/live/src/chirp.rs


def sweep(fs):
    t = np.arange(int(SECONDS * fs)) / fs
    phase = 2 * np.pi * (FROM * t + (TO - FROM) / (2 * SECONDS) * t**2)
    return np.sin(np.pi * t / SECONDS) * np.sin(phase)


def thuds(x, fs):
    """Samples at which the noise of the keys begins. It is loudest below the sweep."""
    ms = fs // 1000
    low = sosfiltfilt(butter(4, (200, 2400), "band", fs=fs, output="sos"), x)
    level = np.sqrt(np.convolve(low**2, np.ones(ms) / ms, "same"))
    loud = 0.3 * np.percentile(level, 99.5)
    found, at = [], 100 * ms
    while at < len(x) - 250 * ms:
        if level[at] < loud:
            at += 1
            continue
        near = level[at - 20 * ms:at + 20 * ms]
        found.append(at - 20 * ms + int(np.argmax(near > 0.1 * near.max())))
        at += 400 * ms
    return found


def sweep_start(match, fs, key):
    """Samples from the thud at `key` to the sweep, or None. Echoes follow it, so it is the first
    sharp rise of the match, and little matches just before it."""
    ms = fs // 1000
    after = match[key + 5 * ms:key + 200 * ms]
    start = int(np.argmax(after > 0.6 * after.max()))
    before = match[key + 5 * ms + start - 8 * ms:key + 5 * ms + start - 2 * ms]
    if after[start:start + 5 * ms].max() < 4 * np.median(before):
        return None
    return 5 * ms + start


def measure(x, fs):
    """Seconds from thud to sweep of each strike, and the number of thuds."""
    pattern = sweep(fs)
    match = np.abs(hilbert(fftconvolve(x, pattern[::-1])[len(pattern) - 1:]))
    keys = thuds(x, fs)
    starts = [sweep_start(match, fs, key) for key in keys]
    return [start / fs for start in starts if start is not None], len(keys)


def main():
    if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
        path = sys.argv[1]
    else:
        device = sys.argv[1] if len(sys.argv) > 1 else "plughw:CARD=C920"
        path = OUT
        path.parent.mkdir(exist_ok=True)
        print("Recording for 20 seconds. Strike a key hard once a second.")
        command = ["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", "48000", "-c", "1", "-d", "20"]
        subprocess.run([*command, path], check=True)
    x, fs = soundfile.read(path, always_2d=True)
    x = x[:, 0]
    print(f"Loudest sample {np.abs(x).max():.2f} of 1")
    gaps, struck = measure(x, fs)
    print(f"Heard {struck} strikes, {len(gaps)} of them with a clear sweep")
    if len(gaps) < 3:
        sys.exit("Too few. Is the live program in its test mode, and loud enough?")
    gaps = 1e3 * np.array(gaps)
    print("Thud to sweep in ms:", ", ".join(f"{g:.0f}" for g in gaps))
    low, middle, high = np.percentile(gaps, [25, 50, 75])
    print(f"Median {middle:.0f} ms, half of them from {low:.0f} to {high:.0f} ms")


if __name__ == "__main__":
    main()
