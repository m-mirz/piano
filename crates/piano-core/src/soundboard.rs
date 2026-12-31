use crate::random::Random;
use crate::{fft, hammer_speed, Complex, Convolver, NoteParams, Strike};
use std::f64::consts::{PI, TAU};

/// Length of the synthetic response in seconds.
const LENGTH: f64 = 1.0;
/// Energy a mode loses per radian.
const LOSS: f64 = 0.02;
/// The gain is right on average from each frequency divided by this to it times this: half an octave.
const BAND: f64 = 1.19;

/// Gain in dB by frequency in Hz, from force on the bridge to sound. Estimated by
/// analysis/tone.py from the Salamander Grand, a Yamaha C5 recorded by Alexander Holm, so it
/// includes that room and those microphones.
const GAIN: [(f64, f64); 20] = [
    (27.0, -23.0),
    (37.0, -20.9),
    (51.0, -17.2),
    (71.0, -8.4),
    (97.0, -0.6),
    (134.0, 0.0),
    (185.0, -2.2),
    (255.0, -5.9),
    (352.0, -7.8),
    (485.0, -7.4),
    (668.0, -6.8),
    (921.0, -7.2),
    (1270.0, -6.2),
    (1750.0, -6.3),
    (2412.0, -8.6),
    (3325.0, -10.0),
    (4583.0, -13.9),
    (6316.0, -16.7),
    (8706.0, -22.5),
    (12000.0, -32.7),
];

/// Power of what differs between the channels, relative to what they share. In the recordings the
/// levels of a partial in the two channels differ by 7 to 8 dB rms from 300 Hz up.
const SIDE_POWER: f64 = 0.5;

/// From force on the bridge to sound in two channels. The left one is `middle` plus `middle`
/// convolved with `side`, the right one is `middle` minus the same. As `side` acts on the sum of
/// all notes, it costs little, and an engine can let `middle` act before the strings.
pub struct Soundboard {
    pub middle: Vec<f64>,
    pub side: Vec<f64>,
    fs: f64,
    /// Gain of both channels together, relative to [`gain`].
    level: f64,
    /// Of `middle` and of `side`.
    power: [Spectrum; 2],
}

impl Soundboard {
    /// A soundboard with random modes that has the measured gain.
    pub fn synthetic(fs: f64) -> Self {
        let mut middle = modes(fs);
        let scale = 1.0 / (mean_gain(&middle, fs) * (1.0 + SIDE_POWER).sqrt());
        middle.iter_mut().for_each(|x| *x *= scale);
        let side = side(fs);
        Self {
            power: [spectrum(&middle, fs), spectrum(&side, fs)],
            middle,
            side,
            fs,
            // `modes` has the gain of [`gain`] itself.
            level: scale * (1.0 + SIDE_POWER).sqrt(),
        }
    }

    /// Gain at `f` Hz, on average over its modes and both channels.
    pub fn gain(&self, f: f64) -> f64 {
        self.level * gain(f)
    }

    /// Gain for a note that makes it as loud as it would be if the soundboard had the measured gain
    /// at each partial. A mode that happens to lie on a partial makes the note stand out otherwise;
    /// technicians voice such notes to be even.
    pub fn voicing(&self, p: &NoteParams) -> f64 {
        const PARTIALS: u32 = 20;
        const LARGEST: f64 = 2.5;
        let strike = Strike::new(p, self.fs, hammer_speed(0.5));
        let [middle, side] = &self.power;
        let (mut wanted, mut actual) = (0.0, 0.0);
        for n in (1..=PARTIALS).map(f64::from) {
            let f = p.partial(n);
            if f > 0.4 * self.fs {
                break;
            }
            let force = strike.magnitude(TAU * f / self.fs) * p.shape_at_hammer(n);
            // A partial that decays is spread over some frequencies.
            let spread = 0.004 * f;
            let both = (-4..=4)
                .map(|i| f + spread * f64::from(i) / 4.0)
                .map(|f| middle.at(f) * (1.0 + side.at(f)))
                .sum::<f64>()
                / 9.0;
            wanted += (force * gain(f)).powi(2);
            actual += force * force * both;
        }
        (self.level * (wanted / actual).sqrt()).clamp(1.0 / LARGEST, LARGEST)
    }
}

/// Makes two channels of one that `Soundboard::middle` has already acted on.
pub struct Widener(Convolver);

impl Widener {
    pub fn new(soundboard: &Soundboard) -> Self {
        Self(Convolver::new(&soundboard.side))
    }

    /// Reads `left` and overwrites both.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        right.copy_from_slice(left);
        self.0.process(right);
        for (l, r) in left.iter_mut().zip(right) {
            (*l, *r) = (*l + *r, *l - *r);
        }
    }
}

/// A sum of decaying modes with random phases and levels. Real soundboards have a mode about every
/// 20 Hz and lose some 2 % of a mode's energy per radian.
fn modes(fs: f64) -> Vec<f64> {
    let mut random = Random::new(1);
    let mut modes = Vec::new();
    let mut f = 35.0;
    while f < 0.45 * fs {
        // Damping widens a mode, which lowers its peak; this keeps the average level.
        let level = gain(f) * (PI * f * LOSS).sqrt() * (0.3 + 1.4 * random.next());
        modes.push((f, Complex::polar(level, TAU * random.next())));
        f += 22.0 * (0.5 + random.next());
    }
    // Chance makes whole bands too strong or too weak, as neighbours add up or cancel.
    for _ in 0..4 {
        let power = spectrum(&sum(&modes, fs), fs);
        for (f, start) in &mut modes {
            let k = power.bin(*f / BAND)..power.bin(*f * BAND) + 1;
            let count = k.len() as f64;
            let ratio = k
                .map(|k| power.values[k] / gain(k as f64 * power.width).powi(2))
                .sum::<f64>()
                / count;
            let by = 1.0 / ratio.sqrt();
            *start = Complex::new(start.re * by, start.im * by);
        }
    }
    sum(&modes, fs)
}

/// Impulse response of modes given by frequency and state at the start.
fn sum(modes: &[(f64, Complex)], fs: f64) -> Vec<f64> {
    let mut out = vec![0.0; (LENGTH * fs) as usize];
    for &(f, start) in modes {
        let turn = Complex::polar((-PI * f * LOSS / fs).exp(), TAU * f / fs);
        let end = 1e-7 * start.abs();
        let mut z = start;
        for o in &mut out {
            *o += z.im;
            z = z * turn;
            if z.abs() < end {
                break;
            }
        }
    }
    // Nothing moves before the force acts; a short rise removes the jump that random phases leave.
    let rise = (2e-4 * fs) as usize;
    for (i, o) in out.iter_mut().take(rise).enumerate() {
        *o *= 0.5 - 0.5 * (PI * i as f64 / rise as f64).cos();
    }
    out
}

/// Interpolates [`GAIN`] over the logarithm of frequency, and goes on in a straight line past its end.
fn gain(f: f64) -> f64 {
    let i = GAIN[1..GAIN.len() - 1]
        .iter()
        .take_while(|p| p.0 < f)
        .count();
    let ((f0, g0), (f1, g1)) = (GAIN[i], GAIN[i + 1]);
    10f64.powf((g0 + (g1 - g0) * (f / f0).ln() / (f1 / f0).ln()) / 20.0)
}

/// Noise that decays within some 10 ms. It leaves out low frequencies, whose waves are so
/// long that both microphones hear the same.
fn side(fs: f64) -> Vec<f64> {
    const DECAY: f64 = 0.01;
    const LOWEST: f64 = 200.0;
    let mut random = Random::new(2);
    let mut out: Vec<f64> = (0..(5.0 * DECAY * fs) as usize)
        .map(|i| (random.next() - 0.5) * (-(i as f64) / (DECAY * fs)).exp())
        .collect();
    let keep = (-TAU * LOWEST / fs).exp();
    for _ in 0..2 {
        let (mut last, mut y) = (0.0, 0.0);
        for x in &mut out {
            y = keep * (y + *x - last);
            last = *x;
            *x = y;
        }
    }
    let gain = SIDE_POWER.sqrt() / mean_gain(&out, fs);
    out.iter_mut().for_each(|x| *x *= gain);
    out
}

/// Power of a response by frequency.
struct Spectrum {
    values: Vec<f64>,
    /// Distance of the values in Hz.
    width: f64,
}

impl Spectrum {
    fn at(&self, f: f64) -> f64 {
        self.values[self.bin(f)]
    }

    fn bin(&self, f: f64) -> usize {
        ((f / self.width) as usize).min(self.values.len() - 1)
    }
}

fn spectrum(response: &[f64], fs: f64) -> Spectrum {
    let n = response.len().max(1 << 14).next_power_of_two();
    let mut x = vec![Complex::default(); n];
    for (x, &r) in x.iter_mut().zip(response) {
        x.re = r;
    }
    fft(&mut x);
    Spectrum {
        values: x[..n / 2].iter().map(|c| c.abs().powi(2)).collect(),
        width: fs / n as f64,
    }
}

/// Root mean square of the response's gain between 200 Hz and 2 kHz.
fn mean_gain(response: &[f64], fs: f64) -> f64 {
    let power = spectrum(response, fs);
    let band = &power.values[power.bin(200.0)..power.bin(2000.0)];
    (band.iter().sum::<f64>() / band.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_has_the_measured_gain() {
        let fs = 48_000.0;
        let power = spectrum(&modes(fs), fs);
        for i in 1..14 {
            let f = 80.0 * 2f64.powf(f64::from(i) / 2.0);
            let band = power.bin(f / BAND)..power.bin(f * BAND);
            let count = band.len() as f64;
            let ratio = band
                .map(|k| power.values[k] / gain(k as f64 * power.width).powi(2))
                .sum::<f64>()
                / count;
            let error = 10.0 * ratio.log10();
            assert!(error.abs() < 2.5, "{f:.0} Hz: {error:.1} dB");
        }
    }
}
