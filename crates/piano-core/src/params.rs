//! Physical parameters per note.
//!
//! These are plausible starting values, not measurements of one instrument.
//! They follow the general shape of published piano data and are to be refitted
//! against recordings before the engines are judged.

pub const FIRST_KEY: u8 = 21;
pub const LAST_KEY: u8 = 108;

#[derive(Clone, Copy, Debug)]
pub struct NoteParams {
    pub key: u8,
    /// Fundamental the string would have without stiffness, in Hz.
    pub f0: f64,
    /// Inharmonicity coefficient.
    pub b: f64,
    /// Decay rate is `loss_const + loss_quad * f^2`, in 1/s.
    pub loss_const: f64,
    pub loss_quad: f64,
    /// Hammer position as a fraction of string length.
    pub strike: f64,
    /// Duration of the fixed M1 force pulse, in seconds.
    pub contact: f64,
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
        Self {
            key,
            f0: pitch / (1.0 + b).sqrt(),
            b,
            loss_const: interp_log(
                m,
                &[
                    (21.0, 0.15),
                    (36.0, 0.25),
                    (60.0, 1.1),
                    (96.0, 9.2),
                    (108.0, 18.0),
                ],
            ),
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
            contact: interp_log(m, &[(21.0, 4.0e-3), (60.0, 2.0e-3), (108.0, 0.5e-3)]),
        }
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

    /// Amplitude decay rate at `f` Hz, in 1/s.
    pub fn decay(&self, f: f64) -> f64 {
        self.loss_const + self.loss_quad * f * f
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
