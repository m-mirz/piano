//! Waveguide strings: one delay loop each, with dispersion, tuning and loss filters.
//!
//! The strike and the soundboard's response to it are computed beforehand and played into the loops
//! at the bridge. Moving the soundboard before the strings is what makes the synthesis "commuted".
pub mod design;
mod excitation;

use design::LoopDesign;
use excitation::Excitation;
use piano_core::{
    Damper, Engine, Mix, Noises, NoteParams, Resonance, Soundboard, Widener, FIRST_KEY, LAST_KEY,
};
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Loops that run side by side, so that the compiler can use vector instructions: up to three
/// strings, then their motion parallel to the soundboard.
const LANES: usize = 4;
type Lanes = [f64; LANES];

/// Allpass section in transposed direct form II.
struct Allpass {
    a1: Lanes,
    a2: Lanes,
    s1: Lanes,
    s2: Lanes,
}

impl Allpass {
    fn tick(&mut self, x: &mut Lanes) {
        for i in 0..LANES {
            let y = self.a2[i] * x[i] + self.s1[i];
            self.s1[i] = self.a1[i] * (x[i] - y) + self.s2[i];
            self.s2[i] = x[i] - self.a2[i] * y;
            x[i] = y;
        }
    }
}

struct StringLoops {
    /// Circular buffers; `pos` is both the oldest sample and the next write slot.
    lines: [Vec<f64>; LANES],
    pos: [usize; LANES],
    tuning_pole: Lanes,
    tuning_state: Lanes,
    allpasses: Vec<Allpass>,
    /// Loss filter centre tap, then one side of the symmetric rest, halved.
    loss: Vec<Lanes>,
    /// Inputs of the loss filter, twice in a row, so that the last ones always lie in one piece.
    history: Vec<Lanes>,
    newest: usize,
}

impl StringLoops {
    /// The designs are retuned versions of each other, so their filters have the same sizes.
    fn new(designs: &[LoopDesign]) -> Self {
        // Unused lanes repeat the first design and stay silent.
        let lanes: [&LoopDesign; LANES] =
            std::array::from_fn(|i| designs.get(i).unwrap_or(&designs[0]));
        let first = lanes[0];
        assert!(designs
            .iter()
            .all(|d| d.sections.len() == first.sections.len() && d.loss.len() == first.loss.len()));
        let allpasses = (0..first.sections.len())
            .map(|k| Allpass {
                a1: lanes.map(|d| -2.0 * d.sections[k].radius * d.sections[k].angle.cos()),
                a2: lanes.map(|d| d.sections[k].radius.powi(2)),
                s1: [0.0; LANES],
                s2: [0.0; LANES],
            })
            .collect();
        Self {
            lines: lanes.map(|d| vec![0.0; d.delay]),
            pos: [0; LANES],
            tuning_pole: lanes.map(|d| d.tuning_pole),
            tuning_state: [0.0; LANES],
            allpasses,
            loss: (0..first.loss.len())
                .map(|k| lanes.map(|d| d.loss[k] * if k == 0 { 1.0 } else { 0.5 }))
                .collect(),
            history: vec![[0.0; LANES]; 2 * (2 * first.loss.len() - 1)],
            newest: 0,
        }
    }

    /// The waves that come back to the bridge next.
    fn returning(&mut self) -> Lanes {
        let x: Lanes = std::array::from_fn(|i| self.lines[i][self.pos[i]]);
        let mut v = [0.0; LANES];
        for i in 0..LANES {
            v[i] = self.tuning_state[i] - self.tuning_pole[i] * x[i];
            self.tuning_state[i] = x[i] + self.tuning_pole[i] * v[i];
        }
        for a in &mut self.allpasses {
            a.tick(&mut v);
        }
        let length = self.history.len() / 2;
        self.newest = (self.newest + 1) % length;
        self.history[self.newest] = v;
        self.history[self.newest + length] = v;
        let recent = &self.history[self.newest + 1..=self.newest + length];
        let mid = length / 2;
        let mut out: Lanes = std::array::from_fn(|i| self.loss[0][i] * recent[mid][i]);
        for (k, loss) in self.loss.iter().enumerate().skip(1) {
            let (before, after) = (&recent[mid - k], &recent[mid + k]);
            for i in 0..LANES {
                out[i] += loss[i] * (before[i] + after[i]);
            }
        }
        out
    }

    /// Sends waves from the bridge into the strings.
    fn send(&mut self, waves: &Lanes) {
        for ((line, pos), wave) in self.lines.iter_mut().zip(&mut self.pos).zip(waves) {
            line[*pos] = *wave;
            *pos += 1;
            if *pos == line.len() {
                *pos = 0;
            }
        }
    }
}

/// The strings of a note, one loop each, joined at the bridge.
pub struct WaveguideNote {
    loops: StringLoops,
    /// Which lanes the bridge couples, as ones and zeros: not the motion parallel to the soundboard.
    coupled: Lanes,
    /// Level of the strike in each lane.
    levels: Lanes,
    /// Share of the sum of all waves that the bridge takes from each.
    coupling: f64,
    excitation: Excitation,
    damper: Damper,
    /// What the damper leaves of a wave per round trip, now and once it has settled. A sudden change
    /// would click.
    left: f64,
    settled: f64,
    /// Share of the way to `settled` per sample.
    approach: f64,
    f0: f64,
    /// Samples for which the note has been silent, and after how many it stops.
    quiet: usize,
    enough: usize,
    active: bool,
}

/// Time in seconds in which a damper comes to rest on the strings.
const LANDING: f64 = 0.01;
/// Bridge force in newtons below which a note is silent, far below what can be heard.
const SILENT: f64 = 1e-5;

impl WaveguideNote {
    pub fn new(params: NoteParams, fs: f64, soundboard: Option<&Soundboard>) -> Self {
        let design = LoopDesign::new(&params, fs);
        let count = usize::from(params.strings);
        let tuned = |p: NoteParams| {
            if (p.f0, p.b) == (params.f0, params.b) {
                design.clone()
            } else {
                design.retuned(&p, fs)
            }
        };
        let mut designs: Vec<LoopDesign> = (0..count).map(|i| tuned(params.string(i))).collect();
        let mut levels = [0.0; LANES];
        levels[..count].fill(1.0);
        let coupled = levels;
        if params.sideways > 0.0 {
            designs.push(tuned(NoteParams {
                f0: params.f0 * params.sideways_ratio(),
                ..params
            }));
            levels[count] = params.sideways;
        }
        // Waves that move together lose `count` shares each time they meet the bridge.
        let count = count as f64;
        let coupling = (1.0 - (-count * params.bridge_loss / params.f0).exp()) / count;
        Self {
            loops: StringLoops::new(&designs),
            coupled,
            levels,
            coupling,
            excitation: Excitation::new(&params, fs, soundboard),
            damper: Damper::new(params.key),
            left: 1.0,
            settled: 1.0,
            approach: 1.0 - (-1.0 / (LANDING * fs)).exp(),
            f0: params.f0,
            quiet: 0,
            // Longer than a round trip of the lowest string.
            enough: (0.1 * fs) as usize,
            active: false,
        }
    }

    pub fn strike(&mut self, velocity: f64) {
        self.excitation.strike(velocity);
        self.active = true;
        self.quiet = 0;
    }

    fn damp(&mut self, change: impl FnOnce(&mut Damper)) {
        change(&mut self.damper);
        self.settled = (-self.damper.rate() / self.f0).exp();
    }

    /// Adds the bridge force, in newtons, to `out`. Returns false if the note is silent.
    pub fn process_add(&mut self, out: &mut [f32]) -> bool {
        if !self.active {
            return false;
        }
        for o in out.iter_mut() {
            let mut waves = self.loops.returning();
            let mut returned = 0.0;
            self.left += self.approach * (self.settled - self.left);
            for (wave, coupled) in waves.iter_mut().zip(&self.coupled) {
                *wave *= self.left;
                returned += *wave * coupled;
            }
            let strike = self.excitation.tick();
            let taken = self.coupling * returned;
            for i in 0..LANES {
                waves[i] += self.levels[i] * strike - self.coupled[i] * taken;
            }
            self.loops.send(&waves);
            let sum: f64 = waves.iter().sum();
            *o += sum as f32;
            self.quiet = if sum.abs() > SILENT {
                0
            } else {
                self.quiet + 1
            };
        }
        if self.quiet > self.enough && self.excitation.finished() {
            self.active = false;
        }
        true
    }
}

pub struct CommutedEngine {
    first_key: u8,
    notes: Vec<WaveguideNote>,
    resonance: Resonance,
    noises: Option<Noises>,
    widener: Option<Widener>,
}

impl CommutedEngine {
    pub fn new(fs: f64) -> Self {
        let soundboard = Soundboard::synthetic(fs);
        Self::with_params(
            fs,
            FIRST_KEY..=LAST_KEY,
            NoteParams::for_key,
            Some(&soundboard),
        )
    }

    /// Builds only the notes of `keys`, with `params` in place of the standard table.
    /// Without a soundboard, the output is the force on the bridge in newtons.
    pub fn with_params(
        fs: f64,
        keys: RangeInclusive<u8>,
        params: impl Fn(u8) -> NoteParams,
        soundboard: Option<&Soundboard>,
    ) -> Self {
        let first_key = *keys.start();
        let params: Vec<NoteParams> = keys.map(params).collect();
        // Designing a note takes up to seconds in the bass, so every core takes the next key.
        let next = AtomicUsize::new(0);
        let work = || {
            let take = || params.get(next.fetch_add(1, Ordering::Relaxed));
            std::iter::from_fn(take)
                .map(|&p| (p.key, WaveguideNote::new(p, fs, soundboard)))
                .collect::<Vec<_>>()
        };
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(params.len()));
        let mut notes: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("note design panicked"))
                .collect()
        });
        notes.sort_by_key(|(key, _)| *key);
        Self {
            first_key,
            resonance: Resonance::new(params.iter().copied(), fs, soundboard),
            notes: notes.into_iter().map(|(_, s)| s).collect(),
            noises: soundboard.map(|s| Noises::new(fs, s, true)),
            widener: soundboard.map(Widener::new),
        }
    }
}

impl Engine for CommutedEngine {
    fn note_on(&mut self, key: u8, velocity: f64) {
        let index = key.checked_sub(self.first_key).map(usize::from);
        if let Some(i) = index.filter(|&i| i < self.notes.len()) {
            let note = &mut self.notes[i];
            self.resonance.key(i, true);
            note.damp(|d| d.key(true));
            note.strike(velocity);
            if let Some(noises) = &mut self.noises {
                noises.note_on(key, velocity);
            }
        }
    }

    fn note_off(&mut self, key: u8) {
        let index = key.checked_sub(self.first_key).map(usize::from);
        if let Some(i) = index.filter(|&i| i < self.notes.len()) {
            let note = &mut self.notes[i];
            self.resonance.key(i, false);
            note.damp(|d| d.key(false));
            if let Some(noises) = &mut self.noises {
                noises.note_off(key);
            }
        }
    }

    fn pedal(&mut self, position: f64) {
        if self.noises.as_mut().is_some_and(|n| n.pedal(position)) {
            self.resonance.lift();
        }
        self.resonance.pedal(position);
        for note in &mut self.notes {
            note.damp(|d| d.pedal(position));
        }
    }

    fn mix(&mut self, mix: Mix) {
        self.resonance.mix(mix);
        if let Some(noises) = &mut self.noises {
            noises.mix(mix);
        }
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let notes = &mut self.notes;
        self.resonance
            .process(left, self.noises.as_mut(), |i, part| {
                notes[i].process_add(part)
            });
        if let Some(widener) = &mut self.widener {
            widener.process(left, right);
        } else {
            right.copy_from_slice(left);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: u8 = 48;

    /// Strikes the key at the start of the given blocks.
    fn play(strikes: &[usize]) -> Vec<f32> {
        let fs = 48_000.0;
        let soundboard = Soundboard::synthetic(fs);
        let mut engine =
            CommutedEngine::with_params(fs, KEY..=KEY, NoteParams::for_key, Some(&soundboard));
        // They differ each time.
        engine.noises = None;
        let mut out = Vec::new();
        for block in 0..200 {
            if strikes.contains(&block) {
                engine.note_on(KEY, 0.5);
            }
            let (mut left, mut right) = ([0.0; 128], [0.0; 128]);
            engine.process(&mut left, &mut right);
            out.extend(left);
        }
        out
    }

    #[test]
    fn a_strike_does_not_cut_off_the_last() {
        let (first, second, both) = (play(&[0]), play(&[40]), play(&[0, 40]));
        let peak = both.iter().fold(0f32, |m, x| m.max(x.abs()));
        for ((a, b), sum) in first.iter().zip(&second).zip(&both) {
            assert!((a + b - sum).abs() < 1e-3 * peak, "{a} and {b} give {sum}");
        }
    }
}
