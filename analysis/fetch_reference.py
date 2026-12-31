"""Download the reference recordings to data/reference (not committed).

- Salamander Grand Piano V3 by Alexander Holm, a Yamaha C5, CC BY 3.0
  https://github.com/sfzinstruments/SalamanderGrandPiano
- Steinway of the University of Iowa Electronic Music Studios, by Lawrence Fritts, "may be
  downloaded and used for any projects, without restrictions"
  https://theremin.music.uiowa.edu/MISpiano.html

Run from the repository root: .venv/bin/python analysis/fetch_reference.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from notes import NOTES

OUT = Path("data/reference")
SALAMANDER = "https://raw.githubusercontent.com/sfzinstruments/SalamanderGrandPiano/3382bf9496bba2486f5ab0de55a264d1dfc38404/Samples/"
IOWA = "https://theremin.music.uiowa.edu/sound files/MIS/Piano_Other/piano/"
# Sampled in minor thirds from A0 to C8, at 16 velocities. All notes are fetched at layer 8, and
# those of LAYERED at all of LAYERS.
SAMPLED = [f"{name}{octave}" for octave in range(9) for name in ("C", "D#", "F#", "A")][3:33]
LAYERS = [1, 4, 8, 12, 16]
LAYERED = [*NOTES, "F#1", "F#2", "D#3", "A3", "A4", "D#5", "C6", "F#6", "F#7", "C8"]


def files():
    for name in SAMPLED:
        for layer in LAYERS if name in LAYERED else (8,):
            yield SALAMANDER, f"{name}v{layer}.flac", OUT / "salamander"
    for name in NOTES:
        for level in ("pp", "mf", "ff"):
            if name != "A0" or level == "ff":  # A0 was recorded at ff only
                yield IOWA, f"Piano.{level}.{name}.aiff", OUT / "iowa"


def fetch(base, name, folder):
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(base.replace(" ", "%20") + quote(name), timeout=120) as reply:
            data = reply.read()
        path.write_bytes(data)
    return path.stat().st_size


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        sizes = list(pool.map(lambda f: fetch(*f), files()))
    print(f"{len(sizes)} files, {sum(sizes) / 1e6:.0f} MB in {OUT}")
