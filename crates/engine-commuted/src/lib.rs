//! Waveguide string: one delay loop with dispersion, tuning and loss filters.
//!
//! The strike is computed beforehand and played into the loop at the bridge. From M3 it
//! will also contain the soundboard response, which is what makes the synthesis "commuted".
pub mod design;
mod excitation;
mod fft;

use design::LoopDesign;
use excitation::Excitation;
use piano_core::{Engine, NoteParams, FIRST_KEY, LAST_KEY};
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

pub struct WaveguideString {
    design: LoopDesign,
    /// Circular buffer; `pos` is both the oldest sample and the next write slot.
    line: Vec<f64>,
    pos: usize,
    tuning_state: f64,
    allpasses: Vec<Allpass>,
    /// Recent inputs of the loss filter, newest first.
    loss_history: Vec<f64>,
    excitation: Excitation,
    active: bool,
}

impl WaveguideString {
    pub fn new(params: NoteParams, fs: f64) -> Self {
        let design = LoopDesign::new(&params, fs);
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
            excitation: Excitation::new(&params, fs),
            active: false,
            design,
        }
    }

    pub fn strike(&mut self, velocity: f64) {
        self.excitation.strike(velocity);
        self.active = true;
    }

    pub fn design(&self) -> &LoopDesign {
        &self.design
    }

    fn loop_filters(&mut self, x: f64) -> f64 {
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

    /// Adds the bridge force, in newtons, to `out`.
    pub fn process_add(&mut self, out: &mut [f32]) {
        if !self.active {
            return;
        }
        for o in out.iter_mut() {
            let y = self.loop_filters(self.line[self.pos]) + self.excitation.tick();
            self.line[self.pos] = y;
            self.pos = (self.pos + 1) % self.line.len();
            *o += y as f32;
        }
    }
}

pub struct CommutedEngine {
    first_key: u8,
    strings: Vec<WaveguideString>,
}

impl CommutedEngine {
    pub fn new(fs: f64) -> Self {
        Self::with_params(fs, FIRST_KEY..=LAST_KEY, NoteParams::for_key)
    }

    /// Builds only the strings of `keys`, with `params` in place of the standard table.
    pub fn with_params(
        fs: f64,
        keys: RangeInclusive<u8>,
        params: impl Fn(u8) -> NoteParams,
    ) -> Self {
        let first_key = *keys.start();
        let params: Vec<NoteParams> = keys.map(params).collect();
        // Designing a string takes up to seconds in the bass, so every core takes the next key.
        let next = AtomicUsize::new(0);
        let work = || {
            let take = || params.get(next.fetch_add(1, Ordering::Relaxed));
            std::iter::from_fn(take)
                .map(|&p| (p.key, WaveguideString::new(p, fs)))
                .collect::<Vec<_>>()
        };
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(params.len()));
        let mut strings: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("string design panicked"))
                .collect()
        });
        strings.sort_by_key(|(key, _)| *key);
        Self {
            first_key,
            strings: strings.into_iter().map(|(_, s)| s).collect(),
        }
    }
}

impl Engine for CommutedEngine {
    fn note_on(&mut self, key: u8, velocity: f64) {
        let index = key.checked_sub(self.first_key).map(usize::from);
        if let Some(string) = index.and_then(|i| self.strings.get_mut(i)) {
            string.strike(velocity);
        }
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        left.fill(0.0);
        for s in &mut self.strings {
            s.process_add(left);
        }
        right.copy_from_slice(left);
    }
}
