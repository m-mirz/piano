//! What goes into the string loop: a fixed table, coloured by a filter that depends on velocity.
//!
//! The table holds everything about a key that does not depend on velocity: where the hammer strikes
//! and how the soundboard answers. The filter has fixed poles, so that only its numerators depend on velocity:
//! they are a linear fit, and any mix of them is stable (after Bank, 2007).
use piano_core::{
    convolve, fft, hammer_speed, inverse_real, Complex, ForcePulse, NoteParams, Soundboard, Strike,
};
use std::f64::consts::{PI, TAU};

const POLE_PAIRS: usize = 24;
/// Numerators of all sections, then the direct path.
const WEIGHTS: usize = 2 * POLE_PAIRS + 1;
/// Velocities from 0 to 1 that the filter is fitted at.
const VELOCITIES: usize = 21;
/// Samples before the table's first arrival, for the ringing of its band limit.
const LEAD_IN: usize = 16;

/// Response at the bridge that makes the loop's partials start as the modal string's do
/// when a unit impulse strikes at the hammer's position.
///
/// The impulse sends one wave straight to the bridge and one to the other end first, each
/// dispersed over its way. A partial of a stiff string takes up `1 + 2 B n^2` times less of
/// the force than one of a loop with the same tuning.
fn strike_table(p: &NoteParams, fs: f64) -> Vec<f64> {
    let half = ((fs / p.f0) as usize + 128).next_power_of_two();
    let spectrum: Vec<Complex> = (0..=half)
        .map(|k| {
            let x = 0.5 * k as f64 / half as f64;
            let f = x * fs;
            // Fades out between 0.42 and 0.48 of the sample rate.
            let fade = ((0.48 - x) / 0.06).clamp(0.0, 1.0);
            let fade = 0.5 - 0.5 * (PI * fade).cos();
            let n = p.partial_number(f);
            let gain = fade / (1.0 + 2.0 * p.b * n * n);
            let loss = (-p.decay(f) / p.partial_spacing(n)).exp();
            let lead_in = Complex::polar(gain, -TAU * x * LEAD_IN as f64);
            let direct = Complex::polar(1.0, -PI * n * (1.0 - p.strike));
            let round = Complex::polar(loss, -PI * n * (1.0 + p.strike));
            lead_in * (direct - round)
        })
        .collect();
    let mut table = inverse_real(&spectrum);
    let peak = table.iter().fold(0f64, |m, x| m.max(x.abs()));
    let end = table.iter().rposition(|x| x.abs() > 1e-5 * peak);
    table.truncate(end.map_or(0, |i| i + 1));
    table
}

/// One second-order section per pole pair, in parallel, and a direct path.
struct FilterDesign {
    /// Denominators `1 + a1 z^-1 + a2 z^-2`.
    poles: [(f64, f64); POLE_PAIRS],
    /// Numerators by velocity.
    weights: Vec<[f64; WEIGHTS]>,
}

impl FilterDesign {
    fn new(p: &NoteParams, fs: f64) -> Self {
        // Hammer pulses have evenly spaced nulls at high frequencies and are smooth at low ones,
        // so the poles are spaced between evenly and logarithmically.
        let (low, high) = (
            (p.f0 / 2.0).clamp(40.0, 150.0).powf(0.75),
            8000f64.powf(0.75),
        );
        let angle = |i: f64| {
            let at = low + (high - low) * i / (POLE_PAIRS - 1) as f64;
            TAU * at.max(0.25 * low).powf(1.0 / 0.75) / fs
        };
        let poles = std::array::from_fn(|i| {
            let i = i as f64;
            // Neighbours meet where each has lost 3 dB.
            let r = (-(angle(i + 0.5) - angle(i - 0.5)) / 2.0).exp();
            (-2.0 * r * angle(i).cos(), r * r)
        });
        let mut design = Self {
            poles,
            weights: Vec::new(),
        };
        let points = fit_points(p, fs);
        design.weights = (0..VELOCITIES)
            .map(|i| {
                let speed = hammer_speed(i as f64 / (VELOCITIES - 1) as f64);
                design.fit(&Strike::new(p, fs, speed), &points)
            })
            .collect();
        design
    }

    /// Response at `w` rad/sample of each part that has a weight.
    fn basis(&self, w: f64) -> [Complex; WEIGHTS] {
        let z = Complex::polar(1.0, -w);
        let mut out = [Complex { re: 1.0, im: 0.0 }; WEIGHTS];
        for (i, &(a1, a2)) in self.poles.iter().enumerate() {
            let zz = z * z;
            let d = Complex {
                re: 1.0 + a1 * z.re + a2 * zz.re,
                im: a1 * z.im + a2 * zz.im,
            };
            let square = d.re * d.re + d.im * d.im;
            out[2 * i] = Complex {
                re: d.re / square,
                im: -d.im / square,
            };
            out[2 * i + 1] = out[2 * i] * z;
        }
        out
    }

    /// Fits the strike's spectrum with minimum phase: its own phase holds the delay of the
    /// pulse, which would use up most of the filter.
    fn fit(&self, strike: &Strike, points: &[(f64, f64)]) -> [f64; WEIGHTS] {
        let phase = MinimumPhase::new(strike);
        let mut rows = Vec::with_capacity(2 * points.len() + WEIGHTS);
        let targets: Vec<Complex> = points
            .iter()
            .map(|&(w, _)| Complex::polar(strike.magnitude(w), phase.at(w)))
            .collect();
        let peak = targets.iter().fold(0f64, |m, t| m.max(t.abs()));
        for (&(w, weight), t) in points.iter().zip(&targets) {
            // Errors count relative to the level, down to 40 dB below the peak.
            let weight = weight / (t.abs() + 1e-2 * peak);
            let basis = self.basis(w);
            let row = |part: fn(&Complex) -> f64| -> Vec<f64> {
                basis.iter().chain([t]).map(|c| weight * part(c)).collect()
            };
            rows.push(row(|c| c.re));
            rows.push(row(|c| c.im));
        }
        least_squares(rows, WEIGHTS).try_into().unwrap()
    }
}

/// Frequencies in rad/sample to fit at, with weights: the partials, points below them, and points
/// between them where they are sparse, to keep the filter smooth.
fn fit_points(p: &NoteParams, fs: f64) -> Vec<(f64, f64)> {
    const MAX_HZ: f64 = 12_000.0;
    let mut points: Vec<(f64, f64)> = (1..)
        .map(|n| p.partial(n as f64))
        .take_while(|&f| f < MAX_HZ)
        // The lowest partials carry most of the level.
        .map(|f| (TAU * f / fs, 1.0 + 4.0 * p.f0 / f))
        .collect();
    // What the soundboard makes of the blow itself lies below the first partial, too.
    let ratio = (p.f0 / 30.0).ln();
    points.extend((0..12).map(|i| {
        let f = 30.0 * (ratio * f64::from(i) / 12.0).exp();
        (TAU * f / fs, 2.0)
    }));
    if points.len() < 52 {
        let low = p.f0 / 2.0;
        points.extend((0..40).map(|i| {
            let f = low + (MAX_HZ - low) * f64::from(i) / 39.0;
            (TAU * f / fs, 0.1)
        }));
    }
    points
}

/// Phase of the filter with a strike's magnitude and the least possible delay.
struct MinimumPhase(Vec<f64>);

impl MinimumPhase {
    const HALF: usize = 1024;

    fn new(strike: &Strike) -> Self {
        let n = 2 * Self::HALF;
        let mut x = vec![Complex::default(); n * strike.steps];
        for (x, &f) in x.iter_mut().zip(&strike.force) {
            x.re = f;
        }
        fft(&mut x);
        let floor = 1e-5 * x[0].abs();
        let log: Vec<Complex> = x[..=Self::HALF]
            .iter()
            .map(|c| Complex {
                re: c.abs().max(floor).ln(),
                im: 0.0,
            })
            .collect();
        // Folding the cepstrum onto positive times makes the filter minimum phase.
        let mut folded: Vec<Complex> = inverse_real(&log)
            .iter()
            .enumerate()
            .map(|(i, &c)| Complex {
                re: match i {
                    0 | Self::HALF => c,
                    i if i < Self::HALF => 2.0 * c,
                    _ => 0.0,
                },
                im: 0.0,
            })
            .collect();
        fft(&mut folded);
        Self(folded[..=Self::HALF].iter().map(|c| c.im).collect())
    }

    fn at(&self, w: f64) -> f64 {
        let x = w / PI * Self::HALF as f64;
        let i = (x as usize).min(Self::HALF - 1);
        self.0[i] + (self.0[i + 1] - self.0[i]) * (x - i as f64)
    }
}

/// Solves the rows, each `count` coefficients and a right-hand side, by Householder reflections.
fn least_squares(mut rows: Vec<Vec<f64>>, count: usize) -> Vec<f64> {
    let scales: Vec<f64> = (0..count)
        .map(|c| rows.iter().map(|r| r[c] * r[c]).sum::<f64>().sqrt())
        .collect();
    for row in &mut rows {
        for (x, s) in row.iter_mut().zip(&scales) {
            *x /= s;
        }
    }
    // Weakly prefers small coefficients to large ones that cancel.
    for c in 0..count {
        let mut row = vec![0.0; count + 1];
        row[c] = 1e-5;
        rows.push(row);
    }
    for c in 0..count {
        let norm = rows[c..].iter().map(|r| r[c] * r[c]).sum::<f64>().sqrt();
        let diagonal = if rows[c][c] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = rows[c..].iter().map(|r| r[c]).collect();
        v[0] -= diagonal;
        let square: f64 = v.iter().map(|x| x * x).sum();
        for k in c..=count {
            let dot: f64 = v.iter().zip(&rows[c..]).map(|(v, r)| v * r[k]).sum();
            for (v, r) in v.iter().zip(&mut rows[c..]) {
                r[k] -= 2.0 * dot / square * v;
            }
        }
    }
    let mut x = vec![0.0; count];
    for c in (0..count).rev() {
        let known: f64 = (c + 1..count).map(|k| rows[c][k] * x[k]).sum();
        x[c] = (rows[c][count] - known) / rows[c][c];
    }
    x.iter().zip(&scales).map(|(x, s)| x / s).collect()
}

/// Coefficients of all sections, by kind, so that the compiler can use vector instructions.
#[derive(Default)]
struct Sections {
    a1: [f64; POLE_PAIRS],
    a2: [f64; POLE_PAIRS],
    b0: [f64; POLE_PAIRS],
    b1: [f64; POLE_PAIRS],
}

/// One strike on its way through the table and the filter.
struct Playing {
    weights: [f64; WEIGHTS],
    sections: Sections,
    s1: [f64; POLE_PAIRS],
    s2: [f64; POLE_PAIRS],
    /// Next sample to play.
    position: usize,
}

/// Strikes of a key that can sound at once. The soundboard still answers to one when the next
/// comes.
const STRIKES: usize = 3;

/// Plays a key's table through its filter.
pub struct Excitation {
    table: Vec<f32>,
    /// None if the table already holds the fixed pulse at full velocity.
    filter: Option<FilterDesign>,
    strikes: [Playing; STRIKES],
    /// Where to stop.
    end: usize,
}

impl Excitation {
    pub fn new(p: &NoteParams, fs: f64, soundboard: Option<&Soundboard>) -> Self {
        let mut table = strike_table(p, fs);
        if let Some(response) = soundboard {
            let voicing = response.voicing(p);
            table = convolve(&table, &response.middle);
            table.iter_mut().for_each(|x| *x *= voicing);
        }
        let filter = if p.fixed_pulse {
            table = convolve(&table, &fixed_pulse(p, fs));
            None
        } else {
            Some(FilterDesign::new(p, fs))
        };
        // Until the slowest pole has decayed by 100 dB.
        let tail = filter.as_ref().map_or(0, |f| {
            let slowest = f.poles.iter().fold(0f64, |m, p| m.max(p.1.sqrt()));
            (1e-5f64.ln() / slowest.ln()) as usize
        });
        let end = table.len() + tail;
        Self {
            table: table.iter().map(|&x| x as f32).collect(),
            filter,
            strikes: std::array::from_fn(|_| Playing::new([0.0; WEIGHTS], end)),
            end,
        }
    }

    pub fn finished(&self) -> bool {
        self.strikes.iter().all(|s| s.position >= self.end)
    }

    /// Starts a strike in place of the oldest.
    pub fn strike(&mut self, velocity: f64) {
        let velocity = velocity.clamp(0.0, 1.0);
        let weights = match &self.filter {
            Some(f) => f.at(velocity),
            None => [velocity; WEIGHTS],
        };
        let oldest = self.strikes.iter_mut().max_by_key(|s| s.position);
        let new = oldest.expect("there is room for a strike");
        *new = Playing::new(weights, 0);
        if let Some(f) = &self.filter {
            for (i, (a1, a2)) in f.poles.iter().enumerate() {
                new.sections.a1[i] = *a1;
                new.sections.a2[i] = *a2;
                new.sections.b0[i] = weights[2 * i];
                new.sections.b1[i] = weights[2 * i + 1];
            }
        }
    }

    pub fn tick(&mut self) -> f64 {
        let mut out = 0.0;
        for strike in &mut self.strikes {
            if strike.position < self.end {
                let x = self.table.get(strike.position).copied().unwrap_or(0.0);
                out += strike.tick(x.into(), self.filter.is_some());
            }
        }
        out
    }
}

impl Playing {
    fn new(weights: [f64; WEIGHTS], position: usize) -> Self {
        Self {
            weights,
            sections: Sections::default(),
            s1: [0.0; POLE_PAIRS],
            s2: [0.0; POLE_PAIRS],
            position,
        }
    }

    fn tick(&mut self, x: f64, filtered: bool) -> f64 {
        self.position += 1;
        let mut out = self.weights[WEIGHTS - 1] * x;
        if filtered {
            let mut y = [0.0; POLE_PAIRS];
            let c = &self.sections;
            for i in 0..POLE_PAIRS {
                y[i] = c.b0[i] * x + self.s1[i];
                self.s1[i] = c.b1[i] * x - c.a1[i] * y[i] + self.s2[i];
                self.s2[i] = -c.a2[i] * y[i];
            }
            out += y.iter().sum::<f64>();
        }
        out
    }
}

impl FilterDesign {
    fn at(&self, velocity: f64) -> [f64; WEIGHTS] {
        let x = velocity * (VELOCITIES - 1) as f64;
        let i = (x as usize).min(VELOCITIES - 2);
        let (a, b) = (&self.weights[i], &self.weights[i + 1]);
        std::array::from_fn(|k| a[k] + (b[k] - a[k]) * (x - i as f64))
    }
}

fn fixed_pulse(p: &NoteParams, fs: f64) -> Vec<f64> {
    let pulse = ForcePulse::new(p, 1.0);
    let count = (pulse.duration * fs).ceil() as usize;
    (0..=count).map(|i| pulse.at(i as f64 / fs)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use piano_core::{FIRST_KEY, LAST_KEY};

    const FS: f64 = 48_000.0;

    /// Level of the filter against the hammer's pulse, also at velocities halfway between fits.
    #[test]
    fn filter_follows_the_hammer_on_all_keys() {
        let mut bad = Vec::new();
        for key in FIRST_KEY..=LAST_KEY {
            let p = NoteParams::for_key(key);
            let design = FilterDesign::new(&p, FS);
            for velocity in [0.0, 0.2125, 0.4875, 0.7625, 1.0] {
                let weights = design.at(velocity);
                let strike = Strike::new(&p, FS, hammer_speed(velocity));
                let levels: Vec<(f64, f64)> = (1..)
                    .map(|n| p.partial(f64::from(n)))
                    .take_while(|&f| f < 5000.0)
                    .map(|f| {
                        let w = TAU * f / FS;
                        let parts = design.basis(w);
                        let sum = parts
                            .iter()
                            .zip(&weights)
                            .fold(Complex::default(), |s, (b, &x)| {
                                s + *b * Complex { re: x, im: 0.0 }
                            });
                        (sum.abs(), strike.magnitude(w))
                    })
                    .collect();
                // Partials 40 dB below the strongest are in a null of the pulse.
                let peak = levels.iter().fold(0f64, |m, l| m.max(l.1));
                let mut errors: Vec<f64> = levels
                    .iter()
                    .filter(|l| l.1 > 0.01 * peak)
                    .map(|l| 20.0 * (l.0 / l.1).log10().abs())
                    .collect();
                let first = errors[0];
                errors.sort_by(f64::total_cmp);
                let mid = errors.len() / 2;
                let median = 0.5 * (errors[(errors.len() - 1) / 2] + errors[mid]);
                println!(
                    "key {key:3} at {velocity:.2}: first {first:.2} median {median:.2} max {:.2} dB",
                    errors[errors.len() - 1]
                );
                // The blow itself, which the soundboard makes heard below the first partial.
                let w = TAU * 100.0 / FS;
                let parts = design.basis(w);
                let sum = parts
                    .iter()
                    .zip(&weights)
                    .fold(Complex::default(), |s, (b, &x)| {
                        s + *b * Complex::new(x, 0.0)
                    });
                let blow = 20.0 * (sum.abs() / strike.magnitude(w)).log10().abs();
                if median > 3.0 || first > 1.0 || (p.f0 > 200.0 && blow > 1.5) {
                    bad.push((key, velocity, first, median, blow));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }
}
