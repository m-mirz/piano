use crate::{fft, Complex};
use std::f64::consts::{PI, TAU};

/// Length of the synthetic response in seconds.
const LENGTH: f64 = 1.0;

/// Impulse response from force on the bridge to sound, for a soundboard that resembles a grand's.
///
/// A sum of decaying modes with random phases and levels. Real soundboards have a mode about every
/// 20 Hz and lose some 2 % of a mode's energy per radian; they radiate little below their first
/// modes and less again at high frequencies. The levels here are plausible, not measured.
pub fn synthetic_soundboard(fs: f64) -> Vec<f64> {
    let count = (LENGTH * fs) as usize;
    let mut random = Random(1);
    let mut out = vec![0.0; count];
    let mut f = 55.0;
    while f < 0.45 * fs {
        let low = (f / 90.0).powi(2) / (1.0 + (f / 90.0).powi(2));
        let high = 1.0 / (1.0 + (f / 3000.0).powi(2));
        // Damping widens a mode, which lowers its peak; this keeps the average level.
        let decay = PI * f * 0.02;
        let level = low * high * decay.sqrt() * (0.3 + 1.4 * random.next());
        let start = Complex::polar(level, TAU * random.next());
        let turn = Complex::polar((-decay / fs).exp(), TAU * f / fs);
        let mut z = start;
        for o in out.iter_mut() {
            *o += z.im;
            z = z * turn;
            if z.abs() < 1e-7 * level {
                break;
            }
        }
        f += 22.0 * (0.5 + random.next());
    }
    // Nothing moves before the force acts; a short rise removes the jump that random phases leave.
    let rise = (2e-4 * fs) as usize;
    for (i, o) in out.iter_mut().take(rise).enumerate() {
        *o *= 0.5 - 0.5 * (PI * i as f64 / rise as f64).cos();
    }
    let gain = 1.0 / mean_gain(&out, fs);
    out.iter_mut().for_each(|o| *o *= gain);
    out
}

/// Root mean square of the response's gain between 200 Hz and 2 kHz.
fn mean_gain(response: &[f64], fs: f64) -> f64 {
    let n = response.len().next_power_of_two();
    let mut x = vec![Complex::default(); n];
    for (x, &r) in x.iter_mut().zip(response) {
        x.re = r;
    }
    fft(&mut x);
    let bin = |f: f64| (f / fs * n as f64) as usize;
    let band = &x[bin(200.0)..bin(2000.0)];
    (band.iter().map(|c| c.abs().powi(2)).sum::<f64>() / band.len() as f64).sqrt()
}

/// SplitMix64, for the same soundboard on every run.
struct Random(u64);

impl Random {
    /// Uniform in 0..1.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}
