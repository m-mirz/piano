use crate::Complex;
use crate::{unison_modes, Hammer, NoteParams};
use std::f64::consts::PI;

/// Partials above this fraction of the sample rate are left out.
const MAX_FREQ: f64 = 0.45;
/// The hammer is dropped after this many seconds without contact, or one period if shorter.
const RELEASE: f64 = 5e-3;

/// Number of partials of a string that fit below the sample rate's limit.
pub fn partial_count(p: &NoteParams, fs: f64) -> usize {
    p.partial_number(MAX_FREQ * fs).floor() as usize
}

/// Force on the bridge per unit of force on the strings from the partials above the first `count`.
/// Far below their own frequencies these follow the hammer without delay. Without them the slow push
/// of the hammer reaches the bridge too strongly or too weakly in the treble.
pub fn residual_force(p: &NoteParams, count: usize) -> f64 {
    (count + 1..count + 20_000)
        .map(|n| {
            let n = n as f64;
            2.0 * p.shape_at_hammer(n) / (PI * n * (1.0 + p.b * n * n))
        })
        .sum()
}

/// One step in time of every mode of a note's strings, as exactly discretised damped resonators:
/// for each partial, one mode per string and one for motion parallel to the soundboard. The imaginary part of a mode's state is its force on the
/// bridge, in newtons.
pub struct ModeStep {
    // Rotation (cos, sin, already scaled by decay) and input gain per mode.
    cos: Vec<f64>,
    sin: Vec<f64>,
    gain_re: Vec<f64>,
    gain_im: Vec<f64>,
}

impl ModeStep {
    /// Covers `count` partials.
    pub fn new(p: &NoteParams, count: usize, dt: f64) -> Self {
        let modes = count * (usize::from(p.strings) + 1);
        let mut s = Self {
            cos: Vec::with_capacity(modes),
            sin: Vec::with_capacity(modes),
            gain_re: Vec::with_capacity(modes),
            gain_im: Vec::with_capacity(modes),
        };
        for n in 1..=count {
            let n = n as f64;
            // Bridge force response to a unit force impulse at the strike point:
            // 4 f0 sin(n pi x) / sqrt(1 + B n^2), with x from the bridge. String mass cancels out.
            let stretch = (1.0 + p.b * n * n).sqrt();
            let gain = 4.0 * p.f0 / stretch * p.shape_at_hammer(n) * dt;
            for mode in unison_modes(p, n) {
                let r = (mode.rate.re * dt).exp();
                let w = (2.0 * PI * p.partial(n) + mode.rate.im) * dt;
                s.cos.push(r * w.cos());
                s.sin.push(r * w.sin());
                s.gain_re.push(gain * mode.weight.re);
                s.gain_im.push(gain * mode.weight.im);
            }
        }
        s
    }

    /// Number of modes.
    pub fn count(&self) -> usize {
        self.cos.len()
    }

    /// Applies `force` to each string, advances, and returns the modes' sum weighted by `weight`.
    pub fn advance(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        force: f64,
        weight: impl Iterator<Item = f64>,
    ) -> f64 {
        let mut sum = 0.0;
        let gains = self.gain_re.iter().zip(&self.gain_im);
        let coeffs = self.cos.iter().zip(&self.sin).zip(gains);
        for (((re, im), ((c, s), (g_re, g_im))), weight) in
            re.iter_mut().zip(im).zip(coeffs).zip(weight)
        {
            let r = *re + g_re * force;
            let i = *im + g_im * force;
            *re = r * c - i * s;
            *im = r * s + i * c;
            sum += *im * weight;
        }
        sum
    }
}

/// Steps per sample while the hammer is near the string. High notes need more, as the felt is
/// stiffer; they have few partials to step.
fn contact_steps(key: u8) -> usize {
    match key {
        ..=52 => 4,
        53..=78 => 8,
        79..=104 => 32,
        105.. => 128,
    }
}

/// A note's strings at the hammer's strike point, stepped finely enough to follow the contact.
pub struct Contact {
    step: ModeStep,
    /// Displacement at the strike point per unit of each mode's bridge force, averaged over the strings.
    compliance: Vec<f64>,
    steps: usize,
    dt: f64,
    release: f64,
}

impl Contact {
    pub fn new(p: &NoteParams, fs: f64) -> Self {
        Self::with_steps(p, fs, contact_steps(p.key))
    }

    /// Uses `steps` per sample in place of the default.
    pub fn with_steps(p: &NoteParams, fs: f64, steps: usize) -> Self {
        let count = partial_count(p, fs);
        let dt = 1.0 / (fs * steps as f64);
        Self {
            step: ModeStep::new(p, count, dt),
            compliance: (1..=count)
                .flat_map(|n| {
                    let shape = p.shape_at_hammer(n as f64) / f64::from(p.strings);
                    // The hammer does not feel the motion parallel to the soundboard.
                    std::iter::repeat_n(shape * mode_displacement(p, n), p.strings.into())
                        .chain((p.sideways > 0.0).then_some(0.0))
                })
                .collect(),
            steps,
            dt,
            release: RELEASE.min(1.0 / p.f0),
        }
    }

    /// Displacement at the strike point, in metres.
    pub fn displacement(&self, im: &[f64]) -> f64 {
        im.iter().zip(&self.compliance).map(|(i, c)| i * c).sum()
    }

    /// Advances string and hammer by one sample, and gives `force` the force of each step.
    /// Returns false once the hammer has left for good.
    pub fn tick(
        &self,
        hammer: &mut Hammer,
        re: &mut [f64],
        im: &mut [f64],
        mut force: impl FnMut(f64),
    ) -> bool {
        let mut string = self.displacement(im);
        for _ in 0..self.steps {
            let f = hammer.step(string, self.dt);
            force(f);
            string = self
                .step
                .advance(re, im, f, self.compliance.iter().copied());
        }
        hammer.separated() <= self.release
    }
}

/// Force of a hammer on each of a note's resting strings.
pub struct Strike {
    /// Newtons, `steps` values per sample.
    pub force: Vec<f64>,
    pub steps: usize,
}

impl Strike {
    pub fn new(p: &NoteParams, fs: f64, speed: f64) -> Self {
        let contact = Contact::new(p, fs);
        let count = contact.step.count();
        let (mut re, mut im) = (vec![0.0; count], vec![0.0; count]);
        let mut hammer = Hammer::new(p.hammer, speed, 0.0);
        let mut force = Vec::new();
        while contact.tick(&mut hammer, &mut re, &mut im, |f| force.push(f)) {}
        let end = force.iter().rposition(|&f| f > 0.0).map_or(0, |i| i + 1);
        force.truncate(end);
        Self {
            force,
            steps: contact.steps,
        }
    }

    /// Spectrum of the force per sample at `w` rad/sample.
    pub fn magnitude(&self, w: f64) -> f64 {
        let turn = Complex::polar(1.0, -w / self.steps as f64);
        let mut z = Complex { re: 1.0, im: 0.0 };
        let mut sum = Complex::default();
        for &f in &self.force {
            sum.re += f * z.re;
            sum.im += f * z.im;
            z = z * turn;
        }
        sum.abs() / self.steps as f64
    }
}

/// Peak displacement of partial `n` along the string per newton of its bridge force.
pub fn mode_displacement(p: &NoteParams, n: usize) -> f64 {
    1.0 / (4.0 * PI * n as f64 * p.f0 * p.f0 * p.string_mass)
}
