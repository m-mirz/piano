"""The test notes and how to render them."""
import subprocess

from scipy.io import wavfile

NOTES = {"A0": 21, "C2": 36, "C4": 60, "A5": 81, "C7": 96}
VELOCITIES = {"soft": 0.2, "medium": 0.5, "hard": 1.0}
ENGINES = {"modal": "o", "commuted": "x"}
RENDER = "target/release/render"


def build():
    subprocess.run(["cargo", "build", "--release", "-q"], check=True)


def render(path, engine, key, velocity, seconds, *mode):
    """Render a note to `path` and return sample rate and signal."""
    cmd = [RENDER, engine, str(key), str(velocity), str(seconds), str(path), *mode]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    fs, x = wavfile.read(path)
    return fs, x[:, 0].astype(float)
