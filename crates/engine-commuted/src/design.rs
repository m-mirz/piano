//! Offline design of the string loop: delay, dispersion and loss filters.
//!
//! The loop resonates wherever its phase lag is a multiple of 2 pi. Dispersion
//! allpasses are placed by dividing the wanted group delay into equal areas
//! (Abel and Smith, 2006), then refined by damped least squares until the lag at
//! each partial is right. The loss filter is a short linear-phase FIR fitted to
//! the gain per round trip that gives each partial its decay time.
use piano_core::NoteParams;
use std::f64::consts::{PI, TAU};

/// Partials up to this frequency are designed for; higher ones are approximate.
pub const DESIGN_MAX_HZ: f64 = 10_000.0;

/// Second-order allpass, stored as its pole pair.
#[derive(Clone, Copy, Debug)]
pub struct PolePair {
    pub radius: f64,
    pub angle: f64,
}

#[derive(Clone, Debug)]
pub struct LoopDesign {
    /// Pure delay in samples, excluding the loss filter's own delay.
    pub delay: usize,
    /// Pole of a first-order allpass that covers the fractional delay.
    pub tuning_pole: f64,
    pub sections: Vec<PolePair>,
    /// Loss filter centre tap, then one side of the symmetric rest.
    pub loss: Vec<f64>,
    pub designed_partials: usize,
}

/// Phase lag beyond one sample of a one-pole allpass with pole `r e^{j angle}`.
fn pole_lag(r: f64, angle: f64, w: f64) -> f64 {
    let d = w - angle;
    2.0 * (r * d.sin()).atan2(1.0 - r * d.cos())
}

fn pole_group_delay(r: f64, angle: f64, w: f64) -> f64 {
    (1.0 - r * r) / (1.0 + r * r - 2.0 * r * (w - angle).cos())
}

impl PolePair {
    fn lag(&self, w: f64) -> f64 {
        2.0 * w + pole_lag(self.radius, self.angle, w) + pole_lag(self.radius, -self.angle, w)
    }
    fn group_delay(&self, w: f64) -> f64 {
        pole_group_delay(self.radius, self.angle, w) + pole_group_delay(self.radius, -self.angle, w)
    }
}

impl LoopDesign {
    pub fn new(p: &NoteParams, fs: f64) -> Self {
        let count = (p.partial_number(DESIGN_MAX_HZ).floor() as usize).max(1);
        let freqs: Vec<f64> = (1..=count)
            .map(|n| TAU * p.partial(n as f64) / fs)
            .collect();
        let period = fs / p.partial(1.0);
        // Short loops have no room for a long loss filter.
        let taps = ((period / 8.0) as usize).min(count / 2).clamp(1, 8);

        let mut d = Self::place_sections(p, fs, taps, count);
        d.designed_partials = count;
        d.refine(p, fs, &freqs);
        d.fit_loss(p, fs, &freqs);
        d
    }

    /// The same loop for a string that is slightly out of tune with this one.
    pub fn retuned(&self, p: &NoteParams, fs: f64) -> Self {
        let freqs: Vec<f64> = (1..=self.designed_partials)
            .map(|n| TAU * p.partial(n as f64) / fs)
            .collect();
        let mut d = self.clone();
        d.refine(p, fs, &freqs);
        d.fit_loss(p, fs, &freqs);
        d
    }

    fn place_sections(p: &NoteParams, fs: f64, taps: usize, partials: usize) -> Self {
        // Everything below is per rad/sample, on a fine grid. It runs past the designed
        // partials so that the highest ones do not sit on the band edge.
        let edge = (TAU * DESIGN_MAX_HZ * 1.25 / fs).max(TAU * p.partial(1.0) / fs * 1.5);
        let hz = fs / TAU;
        let grid = 4000;
        let step = edge / grid as f64;
        let wanted: Vec<f64> = (0..grid)
            .map(|i| fs / p.partial_spacing(p.partial_number((i as f64 + 0.5) * step * hz)))
            .collect();
        let total: f64 = wanted.iter().sum::<f64>() * step;
        let floor = wanted.iter().copied().fold(f64::INFINITY, f64::min);

        let excess = total - floor * edge;
        // A few sections beyond the minimum give the refinement freedom, as long as
        // they leave room for the loss filter and at least one sample of delay.
        let minimum = (excess / TAU).round() as usize;
        let room = ((total - (taps as f64 + 1.6) * edge) / TAU) as usize;
        let count = (minimum + (partials / 2).min(4)).min(room).max(1);
        // Flat delay left once `count` sections each take an area of 2 pi.
        let flat = (total - TAU * count as f64) / edge;

        let mut sections = Vec::with_capacity(count);
        let (mut area, mut start) = (0.0, 0.0);
        for (i, w) in wanted.iter().enumerate() {
            area += (w - flat) * step;
            let end = (i + 1) as f64 * step;
            let last = i + 1 == grid && sections.len() < count;
            if area >= TAU * (sections.len() + 1) as f64 || last {
                let half = (end - start) / 2.0;
                let beta = 0.85;
                let eta = (1.0 - beta * half.cos()) / (1.0 - beta);
                sections.push(PolePair {
                    radius: eta - (eta * eta - 1.0).sqrt(),
                    angle: start + half,
                });
                start = end;
            }
        }

        // Split the flat part into loss filter, whole samples and a remainder.
        let rest = flat - taps as f64;
        let delay = (rest - 0.5).floor().max(1.0);
        let frac = (rest - delay).max(0.05);
        Self {
            delay: delay as usize,
            tuning_pole: (frac - 1.0) / (frac + 1.0),
            sections,
            loss: vec![0.0; taps + 1],
            designed_partials: 0,
        }
    }

    /// Total phase lag round the loop at `w` rad/sample.
    pub fn lag(&self, w: f64) -> f64 {
        let flat = (self.delay + self.loss.len() - 1) as f64 + 1.0;
        flat * w
            + pole_lag(self.tuning_pole, 0.0, w)
            + self.sections.iter().map(|s| s.lag(w)).sum::<f64>()
    }

    pub fn group_delay(&self, w: f64) -> f64 {
        (self.delay + self.loss.len() - 1) as f64
            + pole_group_delay(self.tuning_pole, 0.0, w)
            + self.sections.iter().map(|s| s.group_delay(w)).sum::<f64>()
    }

    pub fn loss_gain(&self, w: f64) -> f64 {
        self.loss
            .iter()
            .enumerate()
            .map(|(k, a)| a * (k as f64 * w).cos())
            .sum()
    }

    /// Frequency (rad/sample) and decay rate (per sample) of loop resonance `n`.
    pub fn resonance(&self, n: usize, guess: f64) -> (f64, f64) {
        let mut w = guess;
        for _ in 0..30 {
            w -= (self.lag(w) - TAU * n as f64) / self.group_delay(w);
        }
        (w, -self.loss_gain(w).ln() / self.group_delay(w))
    }

    /// Levenberg-Marquardt on pole positions. Fits tuning at each partial, and the
    /// group delay too: tuning alone can be met by needle-sharp poles that ruin decay.
    fn refine(&mut self, p: &NoteParams, fs: f64, freqs: &[f64]) {
        let cents = 1200.0 / 2f64.ln();
        // A 10% delay error weighs as much as a tuning error of 1 cent.
        let delay_weight = 10.0;
        let targets: Vec<(f64, f64, f64)> = freqs
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                (
                    w,
                    TAU * (i + 1) as f64,
                    fs / p.partial_spacing((i + 1) as f64),
                )
            })
            .collect();
        let residuals = |d: &Self| -> Vec<f64> {
            targets
                .iter()
                .flat_map(|&(w, lag, delay)| {
                    [
                        cents * (d.lag(w) - lag) / (w * delay),
                        delay_weight * (d.group_delay(w) / delay - 1.0),
                    ]
                })
                .collect()
        };
        let cost = |r: &[f64]| r.iter().map(|x| x * x).sum::<f64>();

        let mut r = residuals(self);
        let mut damping = 1e-2;
        for _ in 0..150 {
            let x = self.to_vector();
            let h = 1e-6;
            // One Jacobian row per unknown. Each unknown touches a single section.
            let response = |j: usize, delta: f64, w: f64| {
                if j == 0 {
                    let r = (x[0] + delta).tanh();
                    return (pole_lag(r, 0.0, w), pole_group_delay(r, 0.0, w));
                }
                let base = 1 + (j - 1) / 2 * 2;
                let mut y = [x[base], x[base + 1]];
                y[j - base] += delta;
                let s = PolePair {
                    radius: y[0].tanh(),
                    angle: y[1],
                };
                (s.lag(w), s.group_delay(w))
            };
            let jac: Vec<Vec<f64>> = (0..x.len())
                .map(|j| {
                    targets
                        .iter()
                        .flat_map(|&(w, _, delay)| {
                            let (hi, lo) = (response(j, h, w), response(j, -h, w));
                            [
                                cents * (hi.0 - lo.0) / (2.0 * h * w * delay),
                                delay_weight * (hi.1 - lo.1) / (2.0 * h * delay),
                            ]
                        })
                        .collect()
                })
                .collect();
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let normal: Vec<Vec<f64>> = jac
                .iter()
                .map(|a| jac.iter().map(|b| dot(a, b)).collect())
                .collect();
            let grad: Vec<f64> = jac.iter().map(|a| dot(a, &r)).collect();

            let before = cost(&r);
            while damping < 1e10 {
                let mut a = normal.clone();
                for (i, row) in a.iter_mut().enumerate() {
                    row[i] += damping * row[i] + 1e-12;
                }
                let step = solve(a, grad.clone());
                let next: Vec<f64> = x.iter().zip(&step).map(|(x, s)| x - s).collect();
                let mut trial = self.clone();
                trial.set_vector(&next);
                let rt = residuals(&trial);
                if cost(&rt) < before {
                    *self = trial;
                    r = rt;
                    damping *= 0.2;
                    break;
                }
                damping *= 4.0;
            }
            if before - cost(&r) < 1e-5 * before || before < 1e-6 {
                break;
            }
        }
    }

    // Unknowns: atanh of each radius keeps every pole inside the unit circle.
    fn to_vector(&self) -> Vec<f64> {
        let mut v = vec![self.tuning_pole.atanh()];
        for s in &self.sections {
            v.extend([s.radius.atanh(), s.angle]);
        }
        v
    }

    fn set_vector(&mut self, v: &[f64]) {
        self.tuning_pole = v[0].tanh();
        for (s, x) in self.sections.iter_mut().zip(v[1..].chunks(2)) {
            *s = PolePair {
                radius: x[0].tanh(),
                angle: x[1],
            };
        }
    }

    fn fit_loss(&mut self, p: &NoteParams, fs: f64, freqs: &[f64]) {
        let k = self.loss.len();
        let mut a = vec![vec![0.0; k]; k];
        let mut b = vec![0.0; k];
        let mut add = |w: f64, target: f64, weight: f64| {
            for i in 0..k {
                let ci = weight * (i as f64 * w).cos();
                for (j, x) in a[i].iter_mut().enumerate() {
                    *x += ci * weight * (j as f64 * w).cos();
                }
                b[i] += ci * weight * target;
            }
        };
        let hz = fs / TAU;
        for &w in freqs {
            let loss = p.decay(w * hz) / fs * self.group_delay(w);
            // Weighted so that the error is relative to the decay rate.
            add(w, (-loss).exp(), 1.0 / loss);
        }
        // Lightly steer the ranges below and above the designed partials.
        let first_loss = p.decay(freqs[0] * hz) / fs * self.group_delay(freqs[0]);
        add(0.0, (-first_loss).exp(), 0.1 / first_loss);
        let top = freqs[freqs.len() - 1];
        let guards = 32;
        let scale = freqs.len() as f64 / guards as f64;
        for i in 1..=guards {
            let w = top + (PI - top) * i as f64 / guards as f64;
            let loss = p.decay(w * hz) / p.partial_spacing(p.partial_number(w * hz));
            add(w, (-loss).exp(), 0.1 * scale.sqrt() / loss);
        }
        for (i, row) in a.iter_mut().enumerate() {
            row[i] *= 1.0 + 1e-13;
        }
        self.loss = solve(a, b);
    }
}

/// Gaussian elimination with partial pivoting.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let pivot = (c..n)
            .max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))
            .unwrap();
        a.swap(c, pivot);
        b.swap(c, pivot);
        let row = a[c].clone();
        for r in c + 1..n {
            let f = a[r][c] / row[c];
            for k in c..n {
                a[r][k] -= f * row[k];
            }
            b[r] -= f * b[c];
        }
    }
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| a[c][k] * b[k]).sum();
        b[c] = (b[c] - s) / a[c][c];
    }
    b
}
