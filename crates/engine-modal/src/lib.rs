//! Modal string: one exactly discretised damped resonator per partial.
use piano_core::{Engine, ForcePulse, NoteParams, FIRST_KEY, LAST_KEY};
use std::f64::consts::PI;

/// Partials above this fraction of the sample rate are left out.
const MAX_FREQ: f64 = 0.45;

pub struct ModalString {
    params: NoteParams,
    fs: f64,
    // Rotation (cos, sin, already scaled by decay) and input gain per partial.
    rot_re: Vec<f64>,
    rot_im: Vec<f64>,
    gain: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
    pulse: ForcePulse,
    /// Samples since the last strike.
    age: usize,
    active: bool,
}

impl ModalString {
    pub fn new(params: NoteParams, fs: f64) -> Self {
        let count = params.partial_number(MAX_FREQ * fs).floor() as usize;
        let mut s = Self {
            params,
            fs,
            rot_re: Vec::with_capacity(count),
            rot_im: Vec::with_capacity(count),
            gain: Vec::with_capacity(count),
            re: vec![0.0; count],
            im: vec![0.0; count],
            pulse: ForcePulse::new(&params, 0.0),
            age: 0,
            active: false,
        };
        for n in 1..=count {
            let n = n as f64;
            let f = params.partial(n);
            let r = (-params.decay(f) / fs).exp();
            let w = 2.0 * PI * f / fs;
            s.rot_re.push(r * w.cos());
            s.rot_im.push(r * w.sin());
            // Bridge force response to a unit force impulse at the strike point:
            // 4 f0 sin(n pi x) / sqrt(1 + B n^2). String mass cancels out.
            let stretch = (1.0 + params.b * n * n).sqrt();
            s.gain
                .push(4.0 * params.f0 / stretch * (n * PI * params.strike).sin() / fs);
        }
        s
    }

    pub fn strike(&mut self, velocity: f64) {
        self.pulse = ForcePulse::new(&self.params, velocity);
        self.age = 0;
        self.active = true;
    }

    pub fn partials(&self) -> usize {
        self.gain.len()
    }

    /// Adds the bridge force, in newtons, to `out`.
    pub fn process_add(&mut self, out: &mut [f32]) {
        if !self.active {
            return;
        }
        for o in out.iter_mut() {
            let force = self.pulse.at(self.age as f64 / self.fs);
            self.age += 1;
            let mut sum = 0.0;
            let coeffs = self.rot_re.iter().zip(&self.rot_im).zip(&self.gain);
            for ((re, im), ((c, s), g)) in self.re.iter_mut().zip(&mut self.im).zip(coeffs) {
                let r = *re + g * force;
                let i = *im;
                *re = r * c - i * s;
                *im = r * s + i * c;
                sum += *im;
            }
            *o += sum as f32;
        }
    }
}

pub struct ModalEngine {
    strings: Vec<ModalString>,
}

impl ModalEngine {
    pub fn new(fs: f64) -> Self {
        Self::with_params(fs, NoteParams::for_key)
    }

    /// Uses `params` in place of the standard table, e.g. for tests.
    pub fn with_params(fs: f64, params: impl Fn(u8) -> NoteParams) -> Self {
        Self {
            strings: (FIRST_KEY..=LAST_KEY)
                .map(|k| ModalString::new(params(k), fs))
                .collect(),
        }
    }
}

impl Engine for ModalEngine {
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
