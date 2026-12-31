"""Build a page for blind listening tests of the two engines: out/listen/index.html

Run from the repository root: .venv/bin/python analysis/listen.py
"""
import base64
import io
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile

from fetch_reference import OUT as REFERENCE
from fetch_reference import SAMPLED
from notes import ENGINES, build, render_stereo
from reference import VELOCITY, from_onset, key_of

OUT = Path("out/listen")
SECONDS = 6
# Name, then (key, velocity, start in seconds) of each note. Notes ring on, as with the pedal down.
# Velocity is a fraction of the recording's 16 layers; the engines get the one that sounds alike.
CLIPS = [
    ("A0, medium", [(21, 0.5, 0)]),
    ("C2, medium", [(36, 0.5, 0)]),
    ("C4, soft", [(60, 0.2, 0)]),
    ("C4, medium", [(60, 0.5, 0)]),
    ("C4, hard", [(60, 1.0, 0)]),
    ("A5, medium", [(81, 0.5, 0)]),
    ("C7, hard", [(96, 1.0, 0)]),
    ("C major chord", [(k, 0.6, 0) for k in (36, 48, 60, 64, 67, 72)]),
    ("Pedalled phrase", [(k, v, 0.3 * i) for i, (k, v) in enumerate(
        [(45, 0.6), (57, 0.4), (60, 0.45), (64, 0.5), (69, 0.6), (72, 0.7), (76, 0.8), (81, 0.6), (76, 0.45), (72, 0.35)])]),
]


def model_velocity(velocity):
    return float(np.interp(16 * velocity, list(VELOCITY), list(VELOCITY.values())))


def finish(fs, x):
    fade = fs // 2
    x[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return fs, x


def clip(notes, engine):
    out = None
    with tempfile.TemporaryDirectory() as folder:
        for i, (key, velocity, start) in enumerate(notes):
            fs, x = render_stereo(f"{folder}/{i}.wav", engine, key, model_velocity(velocity), SECONDS)
            out = np.zeros((SECONDS * fs, 2)) if out is None else out
            at = int(start * fs)
            out[at:] += x[: len(out) - at]
    return finish(fs, out)


def recorded(notes):
    """The same notes from the Salamander Grand. A key between two samples plays the nearest one
    faster or slower, as samplers do."""
    out = None
    for key, velocity, start in notes:
        name = min(SAMPLED, key=lambda n: abs(key_of(n) - key))
        layers = [int(f.stem.split("v")[1]) for f in (REFERENCE / "salamander").glob(f"{name}v*.flac")]
        layer = min(layers, key=lambda n: abs(n - 16 * velocity))
        x, fs = soundfile.read(REFERENCE / "salamander" / f"{name}v{layer}.flac")
        x = x[len(x) - len(from_onset(x.mean(1), fs)):]
        speed = 2 ** ((key - key_of(name)) / 12)
        out = np.zeros((SECONDS * fs, 2)) if out is None else out
        at = int(start * fs)
        t = np.arange(len(out) - at) * speed
        # Level by velocity where the wanted layer was not downloaded.
        gain = 20 ** (model_velocity(velocity) - VELOCITY[layer])
        out[at:] += gain * np.stack([np.interp(t, np.arange(len(x)), c, right=0) for c in x.T], 1)
    return finish(fs, out)


def encode(fs, x):
    file = io.BytesIO()
    soundfile.write(file, x, fs, format="FLAC", subtype="PCM_16")
    return "data:audio/flac;base64," + base64.b64encode(file.getvalue()).decode()


def main():
    build()
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        jobs = [(name, [pool.submit(clip, notes, engine) for engine in ENGINES]) for name, notes in CLIPS]
        clips = []
        for (name, pair), (_, notes) in zip(jobs, CLIPS):
            (fs, a), (_, b) = (job.result() for job in pair)
            b *= np.sqrt(np.mean(a**2) / np.mean(b**2))  # equal loudness
            real_fs, real = recorded(notes)
            real *= np.sqrt(np.mean(a**2) / np.mean(real**2))
            gain = 0.7 / max(np.abs(a).max(), np.abs(b).max(), np.abs(real).max())
            clips.append({"name": name, "audio": [encode(fs, a * gain), encode(fs, b * gain)], "real": encode(real_fs, real * gain)})
    page = PAGE.replace("ENGINES", json.dumps(list(ENGINES))).replace("CLIPS", json.dumps(clips))
    (OUT / "index.html").write_text(page)
    print(f"Open {(OUT / 'index.html').resolve()}")


PAGE = """<!DOCTYPE html>
<html lang="en">
<meta charset="utf-8">
<title>Piano engines: blind test</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 46rem; margin: 2rem auto; padding: 0 1rem; }
  section { border-top: 1px solid #8886; padding: .8rem 0; }
  h2 { font-size: 1.05rem; margin: 0 0 .4rem; }
  button { font: inherit; padding: .3rem .8rem; margin: .15rem; cursor: pointer; }
  button[aria-pressed=true] { outline: 3px solid #3b82f6; }
  output { display: block; min-height: 1.5em; }
</style>
<h1>Blind test of the two engines</h1>
<p>A and B are the two engines, in an order drawn anew for each clip. X repeats one of them.
First say which one X is, as often as you like. Then say which you prefer. Use headphones.</p>
<p>The recording is a real piano, the Salamander Grand (Yamaha C5) by Alexander Holm,
<a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>, adapted: levelled and cut, and in
chords and phrases some notes are shifted by a semitone.</p>
<main></main>
<p><button id="reveal">Show results</button> <button id="stop">Stop sound</button></p>
<output id="results"></output>
<script>
const engines = ENGINES, clips = CLIPS, player = new Audio(), coin = () => Math.random() < 0.5 ? 0 : 1;
const play = src => { player.src = src; player.play(); };
const add = (parent, tag, text, onclick) => {
  const e = document.createElement(tag); e.textContent = text;
  if (onclick) e.onclick = onclick;
  parent.append(e); return e;
};
for (const c of clips) {
  Object.assign(c, { first: coin(), x: coin(), right: 0, trials: 0, prefer: null });
  const s = add(document.querySelector("main"), "section", "");
  add(s, "h2", c.name);
  add(s, "button", "Play A", () => play(c.audio[c.first]));
  add(s, "button", "Play B", () => play(c.audio[1 - c.first]));
  add(s, "button", "Play X", () => play(c.audio[c.x]));
  add(s, "button", "Play recording", () => play(c.real));
  const said = document.createElement("output");
  const guess = side => () => {
    c.trials++;
    if ((side === 0 ? c.first : 1 - c.first) === c.x) c.right++;
    c.x = coin();
    said.textContent = `${c.trials} answered. X is drawn anew.`;
  };
  add(s, "br", "");
  add(s, "button", "X is A", guess(0));
  add(s, "button", "X is B", guess(1));
  add(s, "br", "");
  const choices = [["Prefer A", 0], ["Prefer B", 1], ["No preference", 2]].map(([text, side]) =>
    add(s, "button", text, e => {
      c.prefer = side === 2 ? "none" : engines[side === 0 ? c.first : 1 - c.first];
      choices.forEach(b => b.setAttribute("aria-pressed", b === e.target));
    }));
  s.append(said);
}
document.querySelector("#stop").onclick = () => player.pause();
document.querySelector("#reveal").onclick = () => {
  const out = document.querySelector("#results");
  out.textContent = "";
  let right = 0, trials = 0;
  for (const c of clips) {
    right += c.right; trials += c.trials;
    add(out, "div", `${c.name}: X right ${c.right} of ${c.trials}, prefers ${c.prefer ?? "not answered"} (A was ${engines[c.first]})`);
  }
  // Chance of doing at least this well by guessing.
  let p = 0, term = 0.5 ** trials;
  for (let k = 0; k <= trials; k++) { if (k >= right) p += term; term *= (trials - k) / (k + 1); }
  add(out, "strong", trials ? `In all ${right} of ${trials} right; guessing does as well with a chance of ${(100 * p).toFixed(1)} %.` : "X was not answered.");
};
</script>
</html>
"""

if __name__ == "__main__":
    main()
