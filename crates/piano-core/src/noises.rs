use crate::random::Random;
use crate::{convolve, hammer_speed, inverse_real, Complex, Mix, Soundboard, FULL_SCALE};
use std::f64::consts::PI;

/// Centres in Hz of the bands, an octave each, for which the levels below are given.
const BANDS: [f64; 8] = [45.0, 90.0, 180.0, 350.0, 700.0, 1400.0, 2800.0, 5600.0];

/// A knock or shuffle: noise that swells and fades.
struct Kind {
    /// Energy of the sound in each band in dB, where a tone at full scale has 0 dB after two seconds.
    levels: [f64; 8],
    /// Time in seconds after which the force of each band is largest.
    peaks: [f64; 8],
    /// Change of all levels in dB, by ear.
    by_ear: f64,
}

// All levels are from the Salamander Grand, like the gain of the soundboard. By ear, its keys were
// too loud and its pedal could hardly be heard.
const STRIKE_BY_EAR: f64 = -15.0;
const RELEASE_BY_EAR: f64 = -10.0;
const PEDAL_BY_EAR: f64 = 10.0;

/// Key and hammer at a hammer speed of 1 m/s. Measured below the pitch of notes from D#5 to C8, and
/// between the partials of others from F#2 up. It is about the same for all, and grows with the speed
/// by 1.0 dB per dB.
const STRIKE: Kind = Kind {
    levels: [-55.0, -59.0, -61.0, -55.0, -55.0, -54.0, -64.0, -80.0],
    peaks: [0.02, 0.015, 0.008, 0.008, 0.004, 0.004, 0.002, 0.001],
    by_ear: STRIKE_BY_EAR,
};
/// What the highest keys add to that.
const TICK: Kind = Kind {
    levels: [-200.0, -200.0, -200.0, -200.0, -200.0, -46.5, -59.0, -200.0],
    ..STRIKE
};
/// A key that returns after the hardest strike. Keys without dampers sound the same as others, so
/// this is not the damper.
const RELEASE: Kind = Kind {
    levels: [-81.0, -63.5, -61.0, -76.0, -74.0, -84.0, -105.0, -119.0],
    peaks: [0.04, 0.03, 0.03, 0.04, 0.035, 0.015, 0.015, 0.03],
    by_ear: RELEASE_BY_EAR,
};
const PEDAL_DOWN: Kind = Kind {
    levels: [-73.0, -62.0, -76.0, -88.0, -90.0, -97.0, -102.0, -112.0],
    peaks: [0.05; 8],
    by_ear: PEDAL_BY_EAR,
};
const PEDAL_UP: Kind = Kind {
    levels: [-76.0, -76.0, -78.0, -81.0, -80.0, -86.0, -97.0, -107.0],
    peaks: [0.08; 8],
    by_ear: PEDAL_BY_EAR,
};
/// Typical force in dB, relative to 1 N, that a damper leaves in a partial in each band as it lifts.
/// Fitted to the recorded pedal, which makes all strings ring softly for seconds.
const LIFT: [f64; 8] = [-25.0, -32.0, -60.0, -62.0, -66.0, -75.0, -79.0, -80.0];

/// [`LIFT`] at `f` Hz, in newtons.
pub(crate) fn lift(f: f64) -> f64 {
    let place = (f / BANDS[0]).log2().clamp(0.0, BANDS.len() as f64 - 1.001);
    let (i, part) = (place as usize, place.fract());
    let level = LIFT[i] + (LIFT[i + 1] - LIFT[i]) * part + PEDAL_BY_EAR;
    10f64.powf(level / 20.0)
}

const KINDS: [Kind; 5] = [STRIKE, RELEASE, PEDAL_DOWN, PEDAL_UP, TICK];

/// Noises of each kind. Each time two of them are mixed anew, so that no two sound the same.
const VARIANTS: usize = 4;
/// Noises that can sound at once.
const VOICES: usize = 32;

/// Time in seconds in which a strike is forgotten. Until then it makes the next ones knock less: by
/// ear, the knocks of many keys add up to a ticking that a real piano does not have.
const CROWD: f64 = 0.4;

struct Voice {
    kind: usize,
    /// Two variants and their gains.
    mix: [(usize, f32); 2],
    /// Samples since it started.
    age: usize,
}

/// The noises of keys, hammers and pedal, as forces on the bridge.
pub struct Noises {
    tables: Vec<[Vec<f32>; VARIANTS]>,
    voices: Vec<Voice>,
    /// Velocity of the last strike of each key that is down.
    struck: [f64; 128],
    pedal_down: bool,
    /// Number of recent strikes, each fading over [`CROWD`].
    crowd: f64,
    mix: Mix,
    fs: f64,
    random: Random,
}

impl Noises {
    /// `applied` says that the soundboard does not act on the engine's output any more. Then it is
    /// part of the noises.
    pub fn new(fs: f64, soundboard: &Soundboard, applied: bool) -> Self {
        let mut random = Random::new(3);
        let tables = KINDS
            .iter()
            .map(|kind| {
                std::array::from_fn(|_| {
                    let mut force = force(kind, fs, soundboard, &mut random);
                    if applied {
                        force = convolve(&force, &soundboard.middle);
                    }
                    force.iter().map(|&x| x as f32).collect()
                })
            })
            .collect();
        Self {
            tables,
            voices: Vec::with_capacity(VOICES),
            struck: [0.0; 128],
            pedal_down: false,
            crowd: 0.0,
            mix: Mix::default(),
            fs,
            random,
        }
    }

    pub fn mix(&mut self, mix: Mix) {
        self.mix = mix;
    }

    pub fn note_on(&mut self, key: u8, velocity: f64) {
        self.struck[usize::from(key & 127)] = velocity;
        let gain = self.share() * hammer_speed(velocity);
        self.crowd += 1.0;
        self.start(0, gain);
        let high = ((f64::from(key) - 90.0) / 12.0).min(1.0);
        if high > 0.0 {
            self.start(4, high * gain);
        }
    }

    pub fn note_off(&mut self, key: u8) {
        let velocity = std::mem::take(&mut self.struck[usize::from(key & 127)]);
        if velocity > 0.0 {
            // As the Salamander instrument plays its recordings of releases.
            let gain = 1.0 - 0.82 * (1.0 - velocity * velocity);
            self.start(1, self.share() * gain);
        }
    }

    /// Returns whether the dampers have just left the strings.
    pub fn pedal(&mut self, position: f64) -> bool {
        // Apart, so that a foot that rests in the middle makes no noise.
        if !self.pedal_down && position > 0.6 {
            self.pedal_down = true;
            self.start(2, self.mix.pedal);
            return true;
        }
        if self.pedal_down && position < 0.4 {
            self.pedal_down = false;
            self.start(3, self.mix.pedal);
        }
        false
    }

    /// Gain of a key's noise after the recent strikes.
    fn share(&self) -> f64 {
        self.mix.keys / (1.0 + self.crowd).sqrt()
    }

    fn start(&mut self, kind: usize, gain: f64) {
        let decibels = 6.0 * self.random.next() - 3.0;
        let gain = gain * 10f64.powf(decibels / 20.0);
        let angle = 2.0 * PI * self.random.next();
        let first = (self.random.next() * VARIANTS as f64) as usize;
        let second = (first + 1 + (self.random.next() * (VARIANTS - 1) as f64) as usize) % VARIANTS;
        if self.voices.len() == VOICES {
            // The oldest one has faded most.
            self.voices.remove(0);
        }
        self.voices.push(Voice {
            kind,
            mix: [
                (first, (gain * angle.cos()) as f32),
                (second, (gain * angle.sin()) as f32),
            ],
            age: 0,
        });
    }

    /// Adds the noises to `out`. Returns false if there are none.
    pub fn process_add(&mut self, out: &mut [f32]) -> bool {
        let sounds = !self.voices.is_empty();
        self.crowd *= (-(out.len() as f64) / (CROWD * self.fs)).exp();
        for v in &mut self.voices {
            for (variant, gain) in v.mix {
                let table = &self.tables[v.kind][variant];
                let rest = &table[v.age.min(table.len())..];
                for (o, x) in out.iter_mut().zip(rest) {
                    *o += gain * x;
                }
            }
            v.age += out.len();
        }
        let tables = &self.tables;
        self.voices.retain(|v| v.age < tables[v.kind][0].len());
        sounds
    }
}

/// A force that makes the soundboard sound like `kind`.
fn force(kind: &Kind, fs: f64, soundboard: &Soundboard, random: &mut Random) -> Vec<f64> {
    const LENGTH: f64 = 0.4;
    let count = (LENGTH * fs) as usize;
    let size = count.next_power_of_two();
    let width = fs / size as f64;
    let mut out = vec![0.0; count];
    for (band, &centre) in BANDS.iter().enumerate() {
        // Noise from one neighbour's centre to the other's.
        let mut energy = 0.0;
        let mut spectrum: Vec<Complex> = (0..=size / 2)
            .map(|k| {
                let f = k as f64 * width;
                let share = 1.0 - (f.max(1.0) / centre).log2().abs();
                if share <= 0.0 {
                    return Complex::new(0.0, 0.0);
                }
                energy += share;
                Complex::polar(share.sqrt() / soundboard.gain(f), 2.0 * PI * random.next())
            })
            .collect();
        // Power 1 behind the soundboard, had it no gain in front.
        let scale = size as f64 / (2.0 * energy).sqrt();
        for z in &mut spectrum {
            *z = Complex::new(z.re * scale, z.im * scale);
        }
        let noise = inverse_real(&spectrum);
        let peak = kind.peaks[band];
        let swell = |i: usize| {
            let t = i as f64 / fs / peak;
            // The last part removes the jump at the end.
            t * (1.0 - t).exp() * (1.0 - i as f64 / count as f64)
        };
        let duration = (0..count).map(|i| swell(i).powi(2)).sum::<f64>() / fs;
        let gain =
            FULL_SCALE * (10f64.powf((kind.levels[band] + kind.by_ear) / 10.0) / duration).sqrt();
        for (i, (o, x)) in out.iter_mut().zip(&noise).enumerate() {
            *o += gain * swell(i) * x;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    /// Energy of the sound that follows, in dB as in [`Kind`], until it is over.
    fn energy(noises: &mut Noises) -> f64 {
        let mut sum = 0.0;
        for _ in 0..(3.0 * FS) as usize / 128 {
            let mut out = [0f32; 128];
            if !noises.process_add(&mut out) {
                return 10.0 * (sum / FS / FULL_SCALE.powi(2)).log10();
            }
            sum += out.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        }
        panic!("a noise never stops");
    }

    #[test]
    fn noises_follow_keys_and_pedal() {
        let soundboard = Soundboard::synthetic(FS);
        for applied in [false, true] {
            let mut n = Noises::new(FS, &soundboard, applied);
            n.note_on(60, 0.1);
            let soft = energy(&mut n);
            n.note_off(60);
            assert!(energy(&mut n) < soft, "releases are quieter than strikes");
            n.note_on(60, 1.0);
            // Hammer speeds differ by 18 dB, and chance adds up to 3 dB to each and more as two
            // variants mix.
            let hard = energy(&mut n) - soft;
            assert!((6.0..30.0).contains(&hard), "harder by {hard} dB");

            assert!(n.pedal(1.0), "the dampers leave");
            assert!(energy(&mut n).is_finite());
            // A foot that hovers in the middle is silent.
            for position in [0.9, 0.5, 0.55, 0.45] {
                assert!(!n.pedal(position));
            }
            assert_eq!(energy(&mut n), f64::NEG_INFINITY);
            assert!(!n.pedal(0.0));
            assert!(energy(&mut n).is_finite());
        }
    }

    #[test]
    fn many_strikes_knock_less_each() {
        let mut n = Noises::new(FS, &Soundboard::synthetic(FS), false);
        assert_eq!(n.share(), 1.0);
        (0..8).for_each(|_| n.note_on(60, 0.5));
        assert!((n.share() - 1.0 / 3.0).abs() < 1e-9);
        for _ in 0..(4.0 * FS) as usize / 128 {
            n.process_add(&mut [0.0; 128]);
        }
        assert!(n.share() > 0.99, "a pause restores the knock");
    }

    #[test]
    fn mix_sets_the_level_of_keys_and_pedal_apart() {
        let soundboard = Soundboard::synthetic(FS);
        let levels = |mix| {
            let mut n = Noises::new(FS, &soundboard, false);
            n.mix(mix);
            n.note_on(60, 1.0);
            let keys = energy(&mut n);
            n.pedal(1.0);
            (keys, energy(&mut n))
        };
        let (keys, pedal) = levels(Mix::default());
        let (quiet, loud) = levels(Mix {
            keys: 0.1,
            pedal: 2.0,
            ..Mix::default()
        });
        assert!((keys - quiet - 20.0).abs() < 0.01);
        assert!((loud - pedal - 6.02).abs() < 0.01);
    }

    #[test]
    fn more_noises_than_voices_do_no_harm() {
        let mut n = Noises::new(FS, &Soundboard::synthetic(FS), false);
        for _ in 0..3 * VOICES {
            n.note_on(60, 1.0);
        }
        assert_eq!(n.voices.len(), VOICES);
        assert_eq!(n.voices.capacity(), VOICES, "the audio thread allocated");
        energy(&mut n);
    }
}
