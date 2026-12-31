//! Modal string: one exactly discretised damped resonator per partial, struck by a felt hammer.
use piano_core::{hammer_speed, Engine, ForcePulse, Hammer, NoteParams, FIRST_KEY, LAST_KEY};
use std::f64::consts::PI;

/// Partials above this fraction of the sample rate are left out.
const MAX_FREQ: f64 = 0.45;
/// The hammer is dropped after this many seconds without contact, or one period if shorter.
const RELEASE: f64 = 5e-3;

/// Steps per sample while the hammer is near the string. High notes need more, as the felt is
/// stiffer; they have few partials to step.
fn contact_steps(key: u8) -> usize {
    match key {
        ..=52 => 4,
        53..=78 => 8,
        79.. => 32,
    }
}

/// One step in time of every partial.
struct Step {
    // Rotation (cos, sin, already scaled by decay) and input gain per partial.
    cos: Vec<f64>,
    sin: Vec<f64>,
    gain: Vec<f64>,
}

impl Step {
    fn new(p: &NoteParams, count: usize, dt: f64) -> Self {
        let mut s = Self {
            cos: Vec::with_capacity(count),
            sin: Vec::with_capacity(count),
            gain: Vec::with_capacity(count),
        };
        for n in 1..=count {
            let n = n as f64;
            let f = p.partial(n);
            let r = (-p.decay(f) * dt).exp();
            let w = 2.0 * PI * f * dt;
            s.cos.push(r * w.cos());
            s.sin.push(r * w.sin());
            // Bridge force response to a unit force impulse at the strike point:
            // 4 f0 sin(n pi x) / sqrt(1 + B n^2). String mass cancels out.
            let stretch = (1.0 + p.b * n * n).sqrt();
            s.gain
                .push(4.0 * p.f0 / stretch * (n * PI * p.strike).sin() * dt);
        }
        s
    }

    /// Applies `force`, advances, and returns the partials' sum weighted by `weight`.
    fn advance(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        force: f64,
        weight: impl Iterator<Item = f64>,
    ) -> f64 {
        let mut sum = 0.0;
        let coeffs = self.cos.iter().zip(&self.sin).zip(&self.gain);
        for (((re, im), ((c, s), g)), weight) in re.iter_mut().zip(im).zip(coeffs).zip(weight) {
            let r = *re + g * force;
            let i = *im;
            *re = r * c - i * s;
            *im = r * s + i * c;
            sum += *im * weight;
        }
        sum
    }
}

enum Excitation {
    None,
    /// The pulse, and samples since it started.
    Pulse(ForcePulse, usize),
    Hammer(Hammer),
}

pub struct ModalString {
    params: NoteParams,
    fs: f64,
    contact_steps: usize,
    sample: Step,
    contact: Step,
    /// Displacement at the strike point per unit of each partial's bridge force.
    compliance: Vec<f64>,
    // The imaginary part is the partial's force on the bridge, in newtons.
    re: Vec<f64>,
    im: Vec<f64>,
    excitation: Excitation,
    active: bool,
}

impl ModalString {
    pub fn new(params: NoteParams, fs: f64) -> Self {
        Self::with_contact_steps(params, fs, contact_steps(params.key))
    }

    fn with_contact_steps(params: NoteParams, fs: f64, contact_steps: usize) -> Self {
        let count = params.partial_number(MAX_FREQ * fs).floor() as usize;
        Self {
            params,
            fs,
            contact_steps,
            sample: Step::new(&params, count, 1.0 / fs),
            contact: Step::new(&params, count, 1.0 / (fs * contact_steps as f64)),
            compliance: (1..=count)
                .map(|n| (n as f64 * PI * params.strike).sin() * displacement(&params, n))
                .collect(),
            re: vec![0.0; count],
            im: vec![0.0; count],
            excitation: Excitation::None,
            active: false,
        }
    }

    pub fn strike(&mut self, velocity: f64) {
        self.active = true;
        self.excitation = if self.params.fixed_pulse {
            Excitation::Pulse(ForcePulse::new(&self.params, velocity), 0)
        } else {
            Excitation::Hammer(Hammer::new(
                self.params.hammer,
                hammer_speed(velocity),
                self.displacement(),
            ))
        };
    }

    pub fn partials(&self) -> usize {
        self.re.len()
    }

    /// Displacement at the strike point, in metres.
    fn displacement(&self) -> f64 {
        self.im
            .iter()
            .zip(&self.compliance)
            .map(|(i, c)| i * c)
            .sum()
    }

    /// Adds the bridge force, in newtons, to `out`.
    pub fn process_add(&mut self, out: &mut [f32]) {
        if !self.active {
            return;
        }
        for o in out.iter_mut() {
            *o += self.tick() as f32;
        }
    }

    fn tick(&mut self) -> f64 {
        let ones = std::iter::repeat(1.0);
        let (re, im) = (&mut self.re, &mut self.im);
        match &mut self.excitation {
            Excitation::None => self.sample.advance(re, im, 0.0, ones),
            Excitation::Pulse(pulse, age) => {
                let force = pulse.at(*age as f64 / self.fs);
                *age += 1;
                self.sample.advance(re, im, force, ones)
            }
            Excitation::Hammer(hammer) => {
                let dt = 1.0 / (self.fs * self.contact_steps as f64);
                let weights = || self.compliance.iter().copied();
                let mut string: f64 = im.iter().zip(weights()).map(|(i, c)| i * c).sum();
                for _ in 0..self.contact_steps {
                    let force = hammer.step(string, dt);
                    string = self.contact.advance(re, im, force, weights());
                }
                if hammer.separated() > RELEASE.min(1.0 / self.params.f0) {
                    self.excitation = Excitation::None;
                }
                self.im.iter().sum()
            }
        }
    }
}

/// Peak displacement of partial `n` along the string per newton of its bridge force.
fn displacement(p: &NoteParams, n: usize) -> f64 {
    1.0 / (4.0 * PI * n as f64 * p.f0 * p.f0 * p.string_mass)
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

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    /// What a strike on a resting string did.
    struct Strike {
        /// Energy left in string and hammer, relative to the hammer's at the start.
        energy: f64,
        /// Mean frequency of the partials, weighted by power.
        centroid: f64,
        /// Bridge force of each partial at the end, without its decay.
        amplitudes: Vec<f64>,
    }

    fn strike(key: u8, velocity: f64, steps: usize) -> Strike {
        let p = NoteParams::for_key(key);
        let mut s = ModalString::with_contact_steps(p, FS, steps);
        s.strike(velocity);
        let start = 0.5 * p.hammer.mass * hammer_speed(velocity).powi(2);
        let (mut hammer, mut time) = (0.0, 0.0);
        while let Excitation::Hammer(h) = &s.excitation {
            hammer = h.energy();
            s.tick();
            time += 1.0 / FS;
            assert!(time < 0.1, "key {key}: hammer never left");
        }
        let (mut string, mut power, mut moment) = (0.0, 0.0, 0.0);
        let mut amplitudes = Vec::new();
        for (i, (re, im)) in s.re.iter().zip(&s.im).enumerate() {
            let f = p.partial((i + 1) as f64);
            let square = re * re + im * im;
            let speed = 2.0 * PI * f * displacement(&p, i + 1);
            string += 0.25 * p.string_mass * speed * speed * square;
            power += square;
            moment += f * square;
            amplitudes.push(square.sqrt() * (p.decay(f) * time).exp());
        }
        Strike {
            energy: (string + hammer) / start,
            centroid: moment / power,
            amplitudes,
        }
    }

    #[test]
    fn hammer_is_stable_on_all_keys_and_brightens_with_velocity() {
        for key in FIRST_KEY..=LAST_KEY {
            let mut last = 0.0;
            for velocity in [0.0, 0.2, 0.5, 0.8, 1.0] {
                let s = strike(key, velocity, contact_steps(key));
                assert!(
                    s.energy > 0.0 && s.energy < 1.001,
                    "key {key} at {velocity}: energy {}",
                    s.energy
                );
                // Higher up nearly all power is in the fundamental and the centroid hardly moves.
                if key < 93 {
                    assert!(
                        s.centroid > last,
                        "key {key} at {velocity}: centroid {} after {last}",
                        s.centroid
                    );
                }
                last = s.centroid;
            }
        }
    }

    #[test]
    fn contact_steps_are_fine_enough() {
        for key in FIRST_KEY..=LAST_KEY {
            for velocity in [0.0, 0.2, 0.5, 0.8, 1.0] {
                let coarse = strike(key, velocity, contact_steps(key)).amplitudes;
                let fine = strike(key, velocity, 512).amplitudes;
                let norm: f64 = fine.iter().map(|a| a * a).sum();
                let error: f64 = coarse.iter().zip(&fine).map(|(a, b)| (a - b).powi(2)).sum();
                let error = (error / norm).sqrt();
                assert!(error < 0.01, "key {key} at {velocity}: error {error}");
            }
        }
    }

    #[test]
    fn test_notes_brighten_from_soft_to_hard() {
        for key in [21, 36, 60, 81, 96] {
            let [soft, medium, hard] =
                [0.2, 0.5, 1.0].map(|v| strike(key, v, contact_steps(key)).centroid);
            assert!(
                soft < medium && medium < hard,
                "key {key}: {soft} {medium} {hard}"
            );
        }
    }

    #[test]
    fn harder_strikes_are_louder_on_all_keys() {
        for key in FIRST_KEY..=LAST_KEY {
            let mut last = 0.0;
            for i in 0..=20 {
                let amplitudes = strike(key, f64::from(i) / 20.0, contact_steps(key)).amplitudes;
                let power: f64 = amplitudes.iter().map(|a| a * a).sum();
                assert!(power > last, "key {key}, step {i}: {power} after {last}");
                last = power;
            }
        }
    }
}
