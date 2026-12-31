//! Waveguide strings: one delay loop each, with dispersion, tuning and loss filters.
//!
//! The strike and the soundboard's response to it are computed beforehand and played into the loops
//! at the bridge. Moving the soundboard before the strings is what makes the synthesis "commuted".
pub mod design;
mod excitation;

use design::LoopDesign;
use excitation::Excitation;
use piano_core::{Engine, NoteParams, Soundboard, Widener, FIRST_KEY, LAST_KEY};
use std::ops::RangeInclusive;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Allpass section in transposed direct form II.
struct Allpass {
    a1: f64,
    a2: f64,
    s1: f64,
    s2: f64,
}

impl Allpass {
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.a2 * x + self.s1;
        self.s1 = self.a1 * (x - y) + self.s2;
        self.s2 = x - self.a2 * y;
        y
    }
}

struct StringLoop {
    design: LoopDesign,
    /// Circular buffer; `pos` is both the oldest sample and the next write slot.
    line: Vec<f64>,
    pos: usize,
    tuning_state: f64,
    allpasses: Vec<Allpass>,
    /// Recent inputs of the loss filter, newest first.
    loss_history: Vec<f64>,
}

impl StringLoop {
    fn new(design: LoopDesign) -> Self {
        let allpasses = design
            .sections
            .iter()
            .map(|s| Allpass {
                a1: -2.0 * s.radius * s.angle.cos(),
                a2: s.radius * s.radius,
                s1: 0.0,
                s2: 0.0,
            })
            .collect();
        Self {
            line: vec![0.0; design.delay],
            pos: 0,
            tuning_state: 0.0,
            allpasses,
            loss_history: vec![0.0; 2 * design.loss.len() - 1],
            design,
        }
    }

    /// The wave that comes back to the bridge next.
    fn returning(&mut self) -> f64 {
        let x = self.line[self.pos];
        let c = self.design.tuning_pole;
        let mut v = self.tuning_state - c * x;
        self.tuning_state = x + c * v;
        for a in &mut self.allpasses {
            v = a.tick(v);
        }
        let h = &mut self.loss_history;
        h.rotate_right(1);
        h[0] = v;
        let mid = h.len() / 2;
        let side: f64 = (1..=mid)
            .map(|k| self.design.loss[k] * 0.5 * (h[mid - k] + h[mid + k]))
            .sum();
        self.design.loss[0] * h[mid] + side
    }

    /// Sends a wave from the bridge into the string.
    fn send(&mut self, wave: f64) {
        self.line[self.pos] = wave;
        self.pos = (self.pos + 1) % self.line.len();
    }
}

/// The strings of a note, one loop each, joined at the bridge.
pub struct WaveguideNote {
    loops: Vec<StringLoop>,
    /// Motion parallel to the soundboard, which the bridge does not take part in, and its level.
    sideways: Option<(StringLoop, f64)>,
    /// Waves coming back to the bridge in this sample.
    waves: Vec<f64>,
    /// Share of the sum of all waves that the bridge takes from each.
    coupling: f64,
    excitation: Excitation,
    active: bool,
}

impl WaveguideNote {
    pub fn new(params: NoteParams, fs: f64, soundboard: Option<&[f64]>) -> Self {
        let design = LoopDesign::new(&params, fs);
        let count = usize::from(params.strings);
        let tuned = |ratio: f64| {
            let mut p = params;
            p.f0 *= ratio;
            StringLoop::new(if ratio == 1.0 {
                design.clone()
            } else {
                design.retuned(&p, fs)
            })
        };
        let loops: Vec<StringLoop> = (0..count).map(|i| tuned(params.detune_ratio(i))).collect();
        let sideways =
            (params.sideways > 0.0).then(|| (tuned(params.sideways_ratio()), params.sideways));
        // Waves that move together lose `count` shares each time they meet the bridge.
        let count = count as f64;
        let coupling = (1.0 - (-count * params.bridge_loss / params.f0).exp()) / count;
        Self {
            waves: vec![0.0; loops.len()],
            loops,
            sideways,
            coupling,
            excitation: Excitation::new(&params, fs, soundboard),
            active: false,
        }
    }

    pub fn strike(&mut self, velocity: f64) {
        self.excitation.strike(velocity);
        self.active = true;
    }

    /// Adds the bridge force, in newtons, to `out`.
    pub fn process_add(&mut self, out: &mut [f32]) {
        if !self.active {
            return;
        }
        for o in out.iter_mut() {
            let mut sum = 0.0;
            for (wave, string) in self.waves.iter_mut().zip(&mut self.loops) {
                *wave = string.returning();
                sum += *wave;
            }
            let strike = self.excitation.tick();
            let shared = strike - self.coupling * sum;
            for (wave, string) in self.waves.iter().zip(&mut self.loops) {
                string.send(wave + shared);
                sum += shared;
            }
            if let Some((string, level)) = &mut self.sideways {
                let wave = string.returning() + *level * strike;
                string.send(wave);
                sum += wave;
            }
            *o += sum as f32;
        }
    }
}

pub struct CommutedEngine {
    first_key: u8,
    notes: Vec<WaveguideNote>,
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
        let middle = soundboard.map(|s| s.middle.as_slice());
        let work = || {
            let take = || params.get(next.fetch_add(1, Ordering::Relaxed));
            std::iter::from_fn(take)
                .map(|&p| (p.key, WaveguideNote::new(p, fs, middle)))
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
            notes: notes.into_iter().map(|(_, s)| s).collect(),
            widener: soundboard.map(Widener::new),
        }
    }
}

impl Engine for CommutedEngine {
    fn note_on(&mut self, key: u8, velocity: f64) {
        let index = key.checked_sub(self.first_key).map(usize::from);
        if let Some(note) = index.and_then(|i| self.notes.get_mut(i)) {
            note.strike(velocity);
        }
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        left.fill(0.0);
        for s in &mut self.notes {
            s.process_add(left);
        }
        if let Some(widener) = &mut self.widener {
            widener.process(left, right);
        } else {
            right.copy_from_slice(left);
        }
    }
}
