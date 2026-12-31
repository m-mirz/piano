//! Waveguide string: one delay loop with dispersion, tuning and loss filters.
//!
//! In M1 the excitation is the bare hammer pulse. From M3 it will also contain
//! the soundboard response, which is what makes the synthesis "commuted".
pub mod design;

use design::LoopDesign;
use piano_core::{Engine, ForcePulse, NoteParams, FIRST_KEY, LAST_KEY};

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
    params: NoteParams,
    fs: f64,
    design: LoopDesign,
    /// Circular buffer; `pos` is both the oldest sample and the next write slot.
    line: Vec<f64>,
    pos: usize,
    tuning_state: f64,
    allpasses: Vec<Allpass>,
    /// Recent inputs of the loss filter, newest first.
    loss_history: Vec<f64>,
    pulse: ForcePulse,
    age: usize,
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
            params,
            fs,
            line: vec![0.0; design.delay],
            pos: 0,
            tuning_state: 0.0,
            allpasses,
            loss_history: vec![0.0; 2 * design.loss.len() - 1],
            pulse: ForcePulse::new(&params, 0.0),
            age: 0,
            active: false,
            design,
        }
    }

    /// Travel time from the hammer to the bridge, in seconds.
    fn strike_delay(&self) -> f64 {
        self.params.strike / (2.0 * self.params.f0)
    }

    pub fn strike(&mut self, velocity: f64) {
        self.pulse = ForcePulse::new(&self.params, velocity);
        self.age = 0;
        self.active = true;
        // The wave that leaves away from the bridge enters the loop early, as if it
        // had left the bridge `strike_delay` before the strike. Write that head start
        // into samples that are already in the line.
        let n = self.line.len();
        let lead = self.strike_delay();
        for back in 1..=n {
            let force = self.pulse.at(lead - back as f64 / self.fs);
            self.line[(self.pos + n - back) % n] -= force;
        }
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
        let lead = self.strike_delay();
        for o in out.iter_mut() {
            let t = self.age as f64 / self.fs;
            self.age += 1;
            let returning = self.loop_filters(self.line[self.pos]);
            let y = returning + self.pulse.at(t - lead);
            self.line[self.pos] = y - self.pulse.at(t + lead);
            self.pos = (self.pos + 1) % self.line.len();
            *o += y as f32;
        }
    }
}

pub struct CommutedEngine {
    strings: Vec<WaveguideString>,
}

impl CommutedEngine {
    pub fn new(fs: f64) -> Self {
        Self::with_params(fs, NoteParams::for_key)
    }

    /// Uses `params` in place of the standard table, e.g. for tests.
    pub fn with_params(fs: f64, params: impl Fn(u8) -> NoteParams) -> Self {
        Self {
            strings: (FIRST_KEY..=LAST_KEY)
                .map(|k| WaveguideString::new(params(k), fs))
                .collect(),
        }
    }
}

impl Engine for CommutedEngine {
    fn note_on(&mut self, key: u8, velocity: f64) {
        if (FIRST_KEY..=LAST_KEY).contains(&key) {
            self.strings[usize::from(key - FIRST_KEY)].strike(velocity);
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
