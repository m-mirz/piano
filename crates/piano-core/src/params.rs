//! Physical parameters per note.
//!
//! The hammers are a published fit to one grand piano. The rest are plausible starting
//! values that follow the general shape of published piano data. All are to be refitted
//! against recordings before the engines are judged.

use crate::HammerParams;
use std::f64::consts::PI;

pub const FIRST_KEY: u8 = 21;
pub const LAST_KEY: u8 = 108;

/// Part of a low partial's early decay that goes through the bridge. The rest is lost in the string
/// and sets how slowly the note decays later.
const BRIDGE_SHARE: f64 = 0.75;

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
    /// From the lowest to the highest string of the note, in cents.
    pub detune: f64,
    /// Decay in 1/s that the bridge adds to the first partial for each string that moves along.
    pub bridge_loss: f64,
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
        let b = (-0.0847 * m - 5.82).exp() + (0.0926 * m - 13.64).exp();
        // Equal temperament for the sounding first partial; no stretch tuning yet.
        let pitch = 440.0 * 2f64.powf((m - 69.0) / 12.0);
        // Decay in 1/s of low partials while the strings move together, as they do at first.
        let loss = interp_log(
            m,
            &[
                (21.0, 0.15),
                (36.0, 0.25),
                (60.0, 1.1),
                (96.0, 9.2),
                (108.0, 18.0),
            ],
        );
        Self {
            key,
            f0: pitch / (1.0 + b).sqrt(),
            b,
            loss_const: (1.0 - BRIDGE_SHARE) * loss,
            loss_quad: interp_log(
                m,
                &[
                    (21.0, 1.2e-7),
                    (60.0, 1.0e-7),
                    (96.0, 5.8e-7),
                    (108.0, 8.0e-7),
                ],
            ),
            strike: interp_log(m, &[(21.0, 0.122), (60.0, 0.118), (108.0, 0.07)]),
            strings: string_count(key),
            detune: 0.8,
            bridge_loss: BRIDGE_SHARE * loss / f64::from(string_count(key)),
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
            ..self
        }
    }

    /// Shape of partial `n` at the hammer, as seen from the bridge: positive where a push there first
    /// pushes the bridge the same way.
    pub fn shape_at_hammer(&self, n: f64) -> f64 {
        (n * PI * (1.0 - self.strike)).sin()
    }

    /// Frequency of string `i` relative to the note's.
    pub fn detune_ratio(&self, i: usize) -> f64 {
        // Uneven, as evenly spaced strings beat too regularly.
        let place = match self.strings {
            1 => 0.0,
            2 => [-0.5, 0.5][i],
            _ => [-0.55, 0.1, 0.45][i],
        };
        2f64.powf(self.detune * place / 1200.0)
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

/// Stulov's fit to measured hammers of a grand piano, shared among the strings of the note.
///
/// Mass, stiffness and exponent: Kartofelev and Stulov, Acoustics High Tatras 2009, eq. 9.
/// Relaxation: J. O. Smith, "Physical Audio Signal Processing", section on hysteresis, after
/// Stulov 2003. That fit turns negative for the top three keys, which get none.
fn hammer(key: u8) -> HammerParams {
    let n = f64::from(key - FIRST_KEY + 1);
    let share = 1.0 / f64::from(string_count(key));
    let exponent = 3.7 + 0.015 * n;
    HammerParams {
        mass: share * 1e-3 * (11.074 - 0.074 * n + 1e-4 * n * n),
        // Published in N/mm^p.
        stiffness: share * 183.0 * (0.045 * n).exp() * 1000f64.powf(exponent),
        exponent,
        relaxation: 1e-6 * (248.0 + 1.83 * n - 0.055 * n * n).max(0.0),
    }
}

/// Strings per note, with breaks where many grand pianos have them.
fn string_count(key: u8) -> u8 {
    match key {
        ..=30 => 1,
        31..=42 => 2,
        43.. => 3,
    }
}

/// Piecewise interpolation, linear in x and logarithmic in y.
fn interp_log(x: f64, pts: &[(f64, f64)]) -> f64 {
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
