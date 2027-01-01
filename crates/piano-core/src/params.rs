//! Physical parameters per note.
//!
//! Tuning, inharmonicity and decay are smooth curves through 30 notes of a Yamaha C5, the Salamander
//! Grand by Alexander Holm, measured by analysis/reference.py, and the hammers' felt is fitted to them
//! by analysis/tone.py. The rest are plausible values that follow published piano data.

use crate::random::Random;
use crate::HammerParams;
use std::f64::consts::PI;

pub const FIRST_KEY: u8 = 21;
pub const LAST_KEY: u8 = 108;

#[derive(Clone, Copy, Debug)]
pub struct NoteParams {
    pub key: u8,
    /// Fundamental the string would have without stiffness, in Hz.
    pub f0: f64,
    /// Inharmonicity coefficient.
    pub b: f64,
    /// Decay rate of a string on a rigid bridge is `loss_const + loss_quad * f^2`, in 1/s.
    pub loss_const: f64,
    pub loss_quad: f64,
    /// Distance of the hammer from the end that is not on the bridge, as a fraction of string length.
    pub strike: f64,
    pub strings: u8,
    /// Tuning of each string relative to the note's, in cents. The last is for motion sideways.
    pub detune: [f64; 4],
    /// Inharmonicity of each string relative to `b`.
    pub stiffness: [f64; 3],
    /// Decay in 1/s that the bridge adds to the first partial for each string that moves along.
    pub bridge_loss: f64,
    /// Force on the bridge from motion of the strings parallel to the soundboard, relative to that of
    /// one string's motion towards it. This motion does not lose energy to the bridge, so it lasts.
    pub sideways: f64,
    /// Mass of one string, in kg.
    pub string_mass: f64,
    pub hammer: HammerParams,
    /// Duration of the fixed force pulse, in seconds.
    pub contact: f64,
    /// Drives the string with the fixed pulse instead of the hammer, to measure the string alone.
    pub fixed_pulse: bool,
}

impl NoteParams {
    pub fn for_key(key: u8) -> Self {
        assert!(
            (FIRST_KEY..=LAST_KEY).contains(&key),
            "key {key} is not on the piano"
        );
        let m = f64::from(key);
        // Bass strings (wound) and treble strings each follow an exponential.
        let b = (-0.1016 * m - 6.340).exp() + (0.0917 * m - 13.692).exp();
        // Pianos are tuned wider than equal temperament, as their partials are too wide.
        let stretch = interp(
            m,
            &[
                (21.0, -15.0),
                (36.0, -6.5),
                (48.0, -4.0),
                (69.0, 0.0),
                (81.0, 5.5),
                (90.0, 12.0),
                (96.0, 20.0),
                (108.0, 45.0),
            ],
        );
        let pitch = 440.0 * 2f64.powf((m - 69.0 + stretch / 100.0) / 12.0);
        // Decay in 1/s of low partials while the strings move together, as they do at first.
        let early = interp_log(
            m,
            &[
                (21.0, 0.45),
                (36.0, 1.0),
                (47.0, 1.1),
                (55.0, 1.4),
                (60.0, 2.1),
                (72.0, 3.8),
                (84.0, 9.0),
                (96.0, 20.0),
                (108.0, 36.0),
            ],
        );
        // And later, when what is left moves the bridge little.
        let late = interp_log(
            m,
            &[
                (21.0, 0.17),
                (36.0, 0.13),
                (48.0, 0.18),
                (60.0, 0.33),
                (72.0, 0.55),
                (84.0, 1.1),
                (108.0, 1.8),
            ],
        );
        let strings = string_count(key);
        Self {
            key,
            f0: pitch / (1.0 + b).sqrt(),
            b,
            loss_const: late,
            loss_quad: interp_log(m, &[(21.0, 1.2e-7), (45.0, 5.0e-8), (108.0, 6.0e-8)]),
            strike: interp_log(m, &[(21.0, 0.122), (60.0, 0.118), (108.0, 0.07)]),
            strings,
            detune: detune(key, strings),
            stiffness: stiffness(key, strings),
            bridge_loss: (early - late) / f64::from(strings),
            sideways: match strings {
                1 => 0.25,
                n => 0.1 * f64::from(n),
            },
            string_mass: interp_log(
                m,
                &[
                    (21.0, 0.2),
                    (36.0, 0.035),
                    (60.0, 3.93e-3),
                    (96.0, 4.67e-4),
                    (108.0, 2.5e-4),
                ],
            ),
            hammer: hammer(key),
            fixed_pulse: false,
            contact: interp_log(m, &[(21.0, 4.0e-3), (60.0, 2.0e-3), (108.0, 0.5e-3)]),
        }
    }

    /// One string on a rigid bridge, to measure the string alone.
    pub fn single_string(self) -> Self {
        Self {
            strings: 1,
            bridge_loss: 0.0,
            detune: [0.0; 4],
            stiffness: [1.0; 3],
            sideways: 0.0,
            ..self
        }
    }

    /// Shape of partial `n` at the hammer, as seen from the bridge: positive where a push there first
    /// pushes the bridge the same way.
    pub fn shape_at_hammer(&self, n: f64) -> f64 {
        (n * PI * (1.0 - self.strike)).sin()
    }

    /// The note's parameters with the pitch and stiffness of string `i` alone.
    pub fn string(self, i: usize) -> Self {
        Self {
            f0: self.f0 * 2f64.powf(self.detune[i] / 1200.0),
            b: self.b * self.stiffness[i],
            ..self
        }
    }

    /// Frequency of partial `n` of string `i` relative to the note's.
    pub fn detune_ratio(&self, i: usize, n: f64) -> f64 {
        self.string(i).partial(n) / self.partial(n)
    }

    /// The same for the motion parallel to the soundboard.
    pub fn sideways_ratio(&self) -> f64 {
        2f64.powf(self.detune[3] / 1200.0)
    }

    /// Decay in 1/s that the bridge adds to partial `n` for each string that moves along. The
    /// bridge takes the same share of every wave that meets it, and waves of high partials
    /// return sooner.
    pub fn bridge_rate(&self, n: f64) -> f64 {
        self.bridge_loss * self.partial_spacing(n) / self.f0
    }

    /// Frequency of partial `n` (1-based), in Hz.
    pub fn partial(&self, n: f64) -> f64 {
        n * self.f0 * (1.0 + self.b * n * n).sqrt()
    }

    /// Derivative of [`Self::partial`] with respect to `n`.
    pub fn partial_spacing(&self, n: f64) -> f64 {
        self.f0 * (1.0 + 2.0 * self.b * n * n) / (1.0 + self.b * n * n).sqrt()
    }

    /// Partial number (fractional) that sounds at `f` Hz.
    pub fn partial_number(&self, f: f64) -> f64 {
        let r = (f / self.f0).powi(2);
        // Stable form of the quadratic root in n^2.
        (2.0 * r / (1.0 + (1.0 + 4.0 * self.b * r).sqrt())).sqrt()
    }

    /// Amplitude decay rate at `f` Hz of a string on a rigid bridge, in 1/s.
    pub fn decay(&self, f: f64) -> f64 {
        self.loss_const + self.loss_quad * f * f
    }
}

/// Hammers of a grand piano, shared among the strings of the note.
///
/// Masses are Stulov's (Kartofelev and Stulov, Acoustics High Tatras 2009, eq. 9). The felt is fitted
/// to the Salamander Grand by analysis/tone.py, above E4 on its own. The recordings determine how long
/// the hammer stays on the string better than stiffness and exponent each. The relaxation is a share
/// of the published one (J. O. Smith, "Physical Audio Signal Processing", section on hysteresis, after
/// Stulov 2003), whose fit turns negative for the top three keys; they get none.
fn hammer(key: u8) -> HammerParams {
    let n = f64::from(key - FIRST_KEY + 1);
    let share = 1.0 / f64::from(string_count(key));
    let along = |points| interp_log(f64::from(key), points);
    // Force in N at a fifth of a millimetre of compression, were it not for the hardening.
    let force = along(&[
        (21.0, 0.334),
        (50.0, 1.08),
        (64.0, 1.94),
        (84.0, 4.4),
        (108.0, 175.0),
    ]);
    let exponent = interp(f64::from(key), &[(21.0, 1.81), (64.0, 2.26), (108.0, 2.26)]);
    HammerParams {
        mass: share * 1e-3 * (11.074 - 0.074 * n + 1e-4 * n * n),
        stiffness: share * force * 2e-4f64.powf(-exponent),
        exponent,
        // By ear, the fitted 0.294 and 0.095 mm in the treble left hard strikes too dull.
        hardening: along(&[
            (21.0, 0.495e-3),
            (64.0, 0.277e-3),
            (84.0, 0.240e-3),
            (108.0, 0.085e-3),
        ]),
        relaxation: along(&[(21.0, 0.254), (64.0, 0.234), (84.0, 0.028), (108.0, 0.081)])
            * 1e-6
            * (248.0 + 1.83 * n - 0.055 * n * n).max(0.0),
    }
}

/// Wound strings of one note differ in stiffness, and their partials drift apart. In the Salamander
/// recordings of six notes from F#1 to A2 it differs by 3 to 8 %, from C3 up not visibly.
fn stiffness(key: u8, strings: u8) -> [f64; 3] {
    const LAST_WOUND: u8 = 46;
    match strings {
        2 => [1.0, 0.94, 1.0],
        3 if key <= LAST_WOUND => [1.0, 1.02, 0.95],
        _ => [1.0; 3],
    }
}

/// No two notes of a piano are detuned alike; with one pattern for all, chords beat too regularly.
fn detune(key: u8, strings: u8) -> [f64; 4] {
    let mut random = Random::new(u64::from(key));
    // Lowest to highest string, in cents.
    let spread = 0.35 * (1.2f64 / 0.35).powf(random.next());
    let middle = 0.8 * random.next() + 0.1;
    let sideways = 0.6 * random.next() - 0.3;
    match strings {
        1 => [0.0, 0.0, 0.0, sideways],
        2 => [-0.5 * spread, 0.5 * spread, 0.0, sideways],
        _ => {
            let mean = (1.0 + middle) / 3.0;
            let [a, b, c] = [0.0, middle, 1.0].map(|x| spread * (x - mean));
            [a, b, c, sideways]
        }
    }
}

/// Strings per note, with breaks where many grand pianos have them.
fn string_count(key: u8) -> u8 {
    match key {
        ..=28 => 1,
        29..=42 => 2,
        43.. => 3,
    }
}

/// Piecewise linear interpolation.
fn interp(x: f64, pts: &[(f64, f64)]) -> f64 {
    let i = pts[1..pts.len() - 1].iter().take_while(|p| p.0 < x).count();
    let ((x0, y0), (x1, y1)) = (pts[i], pts[i + 1]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

/// Piecewise interpolation, linear in x and logarithmic in y.
pub(crate) fn interp_log(x: f64, pts: &[(f64, f64)]) -> f64 {
    let i = pts[1..pts.len() - 1].iter().take_while(|p| p.0 < x).count();
    let ((x0, y0), (x1, y1)) = (pts[i], pts[i + 1]);
    y0 * (y1 / y0).powf((x - x0) / (x1 - x0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_number_inverts_partial() {
        for key in FIRST_KEY..=LAST_KEY {
            let p = NoteParams::for_key(key);
            for n in [1.0, 2.5, 20.0] {
                assert!((p.partial_number(p.partial(n)) - n).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn a4_is_440() {
        assert!((NoteParams::for_key(69).partial(1.0) - 440.0).abs() < 1e-9);
    }
}
