use crate::Complex;
use crate::{unison_modes, Hammer, NoteParams, UnisonMode};
use std::f64::consts::PI;

/// Partials above this fraction of the sample rate are left out.
const MAX_FREQ: f64 = 0.45;
/// The hammer is dropped after this many seconds without contact, or one period if shorter.
const RELEASE: f64 = 5e-3;

/// Sums per lane let the compiler use vector instructions.
const LANES: usize = 8;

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

/// One step in time of every mode of a note's strings, as exactly discretised damped resonators.
/// First come all partials of the first string's mode, then those of the next, and last those of the
/// motion parallel to the soundboard. The imaginary part of a mode's state is its force on the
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
        let modes: Vec<Vec<UnisonMode>> = (1..=count).map(|n| unison_modes(p, n as f64)).collect();
        let per_partial = modes.first().map_or(0, Vec::len);
        let total = count * per_partial;
        let mut s = Self {
            cos: Vec::with_capacity(total),
            sin: Vec::with_capacity(total),
            gain_re: Vec::with_capacity(total),
            gain_im: Vec::with_capacity(total),
        };
        for string in 0..per_partial {
            for (n, modes) in modes.iter().enumerate() {
                let n = (n + 1) as f64;
                let mode = &modes[string];
                // Bridge force response to a unit force impulse at the strike point:
                // 4 f0 sin(n pi x) / sqrt(1 + B n^2), with x from the bridge. String mass cancels out.
                let stretch = (1.0 + p.b * n * n).sqrt();
                let gain = 4.0 * p.f0 / stretch * p.shape_at_hammer(n) * dt;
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

    /// Advances the modes from `first` on, as many as `re` and `im` hold, without a force, and
    /// returns the sum of their bridge forces. A damper leaves the share `left` of each.
    pub fn ring(&self, first: usize, re: &mut [f64], im: &mut [f64], left: f64) -> f64 {
        let modes = first..first + re.len();
        let (cos, last_cos) = self.cos[modes.clone()].as_chunks();
        let (sin, last_sin) = self.sin[modes].as_chunks();
        let (re, last_re) = re.as_chunks_mut();
        let (im, last_im) = im.as_chunks_mut();
        let mut sums = [0.0; LANES];
        for (((re, im), cos), sin) in re.iter_mut().zip(im).zip(cos).zip(sin) {
            let (turned_re, turned_im) = turn(re, im, cos, sin);
            *re = each(|i| left * turned_re[i]);
            *im = each(|i| left * turned_im[i]);
            sums = each(|i| sums[i] + im[i]);
        }
        let mut sum: f64 = sums.iter().sum();
        let last = last_re.iter_mut().zip(last_im).zip(last_cos).zip(last_sin);
        for (((re, im), cos), sin) in last {
            (*re, *im) = (
                left * (*re * cos - *im * sin),
                left * (*re * sin + *im * cos),
            );
            sum += *im;
        }
        sum
    }

    /// Applies `force` to each string for one step.
    pub fn push(&self, re: &mut [f64], im: &mut [f64], force: f64) {
        let gains = self.gain_re.iter().zip(&self.gain_im);
        for ((re, im), (g_re, g_im)) in re.iter_mut().zip(im).zip(gains) {
            *re += g_re * force;
            *im += g_im * force;
        }
    }

    /// Applies `force` to each string, advances, and returns the modes' sum weighted by `weights`.
    pub fn advance(&self, re: &mut [f64], im: &mut [f64], force: f64, weights: &[f64]) -> f64 {
        let (cos, last_cos) = self.cos.as_chunks();
        let (sin, last_sin) = self.sin.as_chunks();
        let (gain_re, last_gain_re) = self.gain_re.as_chunks::<LANES>();
        let (gain_im, last_gain_im) = self.gain_im.as_chunks::<LANES>();
        let (weights, last_weights) = weights.as_chunks::<LANES>();
        let (re, last_re) = re.as_chunks_mut();
        let (im, last_im) = im.as_chunks_mut();
        let mut sums = [0.0; LANES];
        let turns = cos.iter().zip(sin).zip(gain_re).zip(gain_im).zip(weights);
        for ((re, im), ((((cos, sin), g_re), g_im), weights)) in re.iter_mut().zip(im).zip(turns) {
            let pushed_re = each(|i| re[i] + g_re[i] * force);
            let pushed_im = each(|i| im[i] + g_im[i] * force);
            (*re, *im) = turn(&pushed_re, &pushed_im, cos, sin);
            sums = each(|i| sums[i] + im[i] * weights[i]);
        }
        let mut sum: f64 = sums.iter().sum();
        for i in 0..last_re.len() {
            let r = last_re[i] + last_gain_re[i] * force;
            let j = last_im[i] + last_gain_im[i] * force;
            last_re[i] = r * last_cos[i] - j * last_sin[i];
            last_im[i] = r * last_sin[i] + j * last_cos[i];
            sum += last_im[i] * last_weights[i];
        }
        sum
    }
}

type Group = [f64; LANES];

/// One operation on a whole group, which compiles to vector instructions.
#[inline(always)]
fn each(f: impl Fn(usize) -> f64) -> Group {
    let mut out = [0.0; LANES];
    for (i, o) in out.iter_mut().enumerate() {
        *o = f(i);
    }
    out
}

#[inline(always)]
fn turn(re: &Group, im: &Group, cos: &Group, sin: &Group) -> (Group, Group) {
    (
        each(|i| re[i] * cos[i] - im[i] * sin[i]),
        each(|i| re[i] * sin[i] + im[i] * cos[i]),
    )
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
///
/// The strings of a note hardly drift apart within a sample. So the hammer meets their average, one
/// mode per partial, and what it does to that in a sample goes to all modes of the partial.
pub struct Contact {
    /// Fine steps of the average string.
    step: ModeStep,
    /// The same over a whole sample.
    sample: ModeStep,
    /// Displacement at the strike point per unit of the average string's bridge force.
    compliance: Vec<f64>,
    steps: usize,
    dt: f64,
    release: f64,
    strings: usize,
    /// Of each mode of the note, in the order of [`ModeStep`].
    weights_re: Vec<f64>,
    weights_im: Vec<f64>,
    /// The average string, and where it would be without the hammer.
    re: Vec<f64>,
    im: Vec<f64>,
    free_re: Vec<f64>,
    free_im: Vec<f64>,
}

impl Contact {
    pub fn new(p: &NoteParams, fs: f64) -> Self {
        Self::with_steps(p, fs, contact_steps(p.key))
    }

    /// Uses `steps` per sample in place of the default.
    pub fn with_steps(p: &NoteParams, fs: f64, steps: usize) -> Self {
        let count = partial_count(p, fs);
        let dt = 1.0 / (fs * steps as f64);
        let average = p.single_string();
        let modes: Vec<Vec<UnisonMode>> = (1..=count).map(|n| unison_modes(p, n as f64)).collect();
        let weights: Vec<Complex> = (0..modes[0].len())
            .flat_map(|string| modes.iter().map(move |m| m[string].weight))
            .collect();
        Self {
            step: ModeStep::new(&average, count, dt),
            sample: ModeStep::new(&average, count, 1.0 / fs),
            compliance: (1..=count)
                .map(|n| p.shape_at_hammer(n as f64) * mode_displacement(p, n))
                .collect(),
            steps,
            dt,
            release: RELEASE.min(1.0 / p.f0),
            strings: p.strings.into(),
            weights_re: weights.iter().map(|w| w.re).collect(),
            weights_im: weights.iter().map(|w| w.im).collect(),
            re: vec![0.0; count],
            im: vec![0.0; count],
            free_re: vec![0.0; count],
            free_im: vec![0.0; count],
        }
    }

    /// Sets the average string from all modes of the note. The hammer does not feel the motion
    /// parallel to the soundboard, the last mode of each partial.
    fn gather(&mut self, re: &[f64], im: &[f64]) {
        let share = 1.0 / self.strings as f64;
        for (average, all) in [(&mut self.re, re), (&mut self.im, im)] {
            average.fill(0.0);
            for string in all.chunks_exact(average.len()).take(self.strings) {
                for (a, x) in average.iter_mut().zip(string) {
                    *a += share * x;
                }
            }
        }
    }

    /// Displacement at the strike point in metres, for the given state of all modes.
    pub fn displacement(&mut self, re: &[f64], im: &[f64]) -> f64 {
        self.gather(re, im);
        self.average_displacement()
    }

    fn average_displacement(&self) -> f64 {
        self.im
            .iter()
            .zip(&self.compliance)
            .map(|(i, c)| i * c)
            .sum()
    }

    /// Advances the hammer and the average string by one sample, and gives `force` the force of
    /// each step. Returns false once the hammer has left for good.
    fn meet(&mut self, hammer: &mut Hammer, mut force: impl FnMut(f64)) -> bool {
        let mut string = self.average_displacement();
        for _ in 0..self.steps {
            let f = hammer.step(string, self.dt);
            force(f);
            string = self
                .step
                .advance(&mut self.re, &mut self.im, f, &self.compliance);
        }
        hammer.separated() <= self.release
    }

    /// Adds what the hammer does within the next sample to all modes, which `ring` has to advance
    /// by that sample without a force. Returns false once the hammer has left for good.
    pub fn tick(
        &mut self,
        hammer: &mut Hammer,
        re: &mut [f64],
        im: &mut [f64],
        ring: impl FnOnce(&mut [f64], &mut [f64]),
        force: impl FnMut(f64),
    ) -> bool {
        self.gather(re, im);
        self.free_re.copy_from_slice(&self.re);
        self.free_im.copy_from_slice(&self.im);
        self.sample
            .ring(0, &mut self.free_re, &mut self.free_im, 1.0);
        let stays = self.meet(hammer, force);
        ring(re, im);
        let count = self.re.len();
        // What the hammer changed.
        for (free, met) in [(&mut self.free_re, &self.re), (&mut self.free_im, &self.im)] {
            for (f, m) in free.iter_mut().zip(met) {
                *f = m - *f;
            }
        }
        let weights = self.weights_re.chunks_exact(count);
        let weights = weights.zip(self.weights_im.chunks_exact(count));
        let modes = re.chunks_exact_mut(count).zip(im.chunks_exact_mut(count));
        for ((re, im), (w_re, w_im)) in modes.zip(weights) {
            let change = self.free_re.iter().zip(&self.free_im);
            let weights = w_re.iter().zip(w_im);
            for (((re, im), (c_re, c_im)), (w_re, w_im)) in
                re.iter_mut().zip(im).zip(change).zip(weights)
            {
                *re += w_re * c_re - w_im * c_im;
                *im += w_re * c_im + w_im * c_re;
            }
        }
        stays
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
        let mut contact = Contact::new(p, fs);
        let mut hammer = Hammer::new(p.hammer, speed, 0.0);
        let mut force = Vec::new();
        while contact.meet(&mut hammer, |f| force.push(f)) {}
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
