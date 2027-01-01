use crate::noises::lift;
use crate::random::Random;
use crate::unison::coupled_modes;
use crate::{Damper, Mix, Noises, NoteParams, Soundboard};
use std::f64::consts::TAU;

/// Share of the bridge's motion at `f` Hz under one note that reaches the strings of another. At
/// high frequencies the soundboard moves more locally.
///
/// Fitted to a grand piano that Lehtonen et al. recorded ("Analysis and modeling of piano
/// sustain-pedal effects", JASA 2007): with the pedal down and only the struck strings damped after
/// 1 to 2 s, the rest is at 3 s some 30 dB below the note in the bass and 45 dB in the treble.
fn transfer(f: f64) -> f64 {
    0.5 / (1.0 + (f / 200.0).powf(1.5))
}

/// Partials above this frequency in Hz are left out: they fade too fast to build up.
const HIGHEST: f64 = 6000.0;
/// State in newtons below which strings are silent, far below what can be heard.
const SILENT: f32 = 1e-6;
/// Most samples that are computed in one go.
pub const CHUNK: usize = 128;

/// Modes that run side by side in vector instructions.
const LANES: usize = 32;
type Lanes = [f32; LANES];

/// Modes of one note's strings. Unused lanes have no gain and stay silent.
struct Group {
    // Rotation per sample, already scaled by decay.
    cos: Lanes,
    sin: Lanes,
    gain_re: Lanes,
    gain_im: Lanes,
    re: Lanes,
    im: Lanes,
    /// Force that a damper leaves behind in each mode as it lifts.
    kick: Lanes,
}

/// The strings of one note, moved by the bridge.
struct Resonator {
    groups: Vec<Group>,
    damper: Damper,
    sounding: bool,
}

impl Resonator {
    fn new(p: &NoteParams, fs: f64, applied: Option<&Soundboard>) -> Self {
        let dt = 1.0 / fs;
        let count = p.partial_number(HIGHEST.min(0.45 * fs)).floor() as usize;
        let modes: Vec<[f64; 5]> = (1..=count)
            .flat_map(|n| {
                let n = n as f64;
                // A bridge that gives way under a force sends waves into the strings against it, by
                // as much as it takes from their own. At a partial's frequency only half of a real
                // force turns with the mode, which the factor of 2 makes up for.
                let gain = -2.0 * transfer(p.partial(n)) * p.bridge_rate(n) * dt;
                let kick = lift(p.partial(n)) * applied.map_or(1.0, |s| s.gain(p.partial(n)));
                coupled_modes(p, n).into_iter().map(move |mode| {
                    let r = (mode.rate.re * dt).exp();
                    let w = (TAU * p.partial(n) + mode.rate.im) * dt;
                    // The bridge force is the imaginary part, and starts at its peak.
                    let (re, im) = (-gain * mode.weight.im, gain * mode.weight.re);
                    // A damper touches each string alone, which moves all modes alike. How much of a
                    // mode the bridge feels is the root of its weight for a strike on all strings.
                    let kick = kick * mode.weight.abs().sqrt();
                    [r * w.cos(), r * w.sin(), re, im, kick]
                })
            })
            .collect();
        let lanes = |modes: &[[f64; 5]], k: usize| {
            std::array::from_fn(|i| modes.get(i).map_or(0.0, |m| m[k] as f32))
        };
        Self {
            groups: modes
                .chunks(LANES)
                .map(|modes| Group {
                    cos: lanes(modes, 0),
                    sin: lanes(modes, 1),
                    gain_re: lanes(modes, 2),
                    gain_im: lanes(modes, 3),
                    re: [0.0; LANES],
                    im: [0.0; LANES],
                    kick: lanes(modes, 4),
                })
                .collect(),
            damper: Damper::new(p.key),
            sounding: false,
        }
    }

    /// Plucks the strings a little if their damper rests on them, as when it leaves.
    fn lift(&mut self, gain: f32, random: &mut Random) {
        if self.damper.rate() == 0.0 {
            return;
        }
        for g in &mut self.groups {
            for (re, kick) in g.re.iter_mut().zip(&g.kick) {
                // The bridge force is the imaginary part, so it does not jump.
                *re += gain * kick * (4.0 * random.next() - 2.0) as f32;
            }
        }
        self.sounding = true;
    }

    /// Adds the strings' force on the bridge to `out`, while `drive` acts on it.
    fn process_add(&mut self, drive: &[f32], out: &mut [f32], fs: f64) {
        let left = (-self.damper.rate() / fs).exp() as f32;
        let mut sums = [[0f32; LANES]; CHUNK];
        let mut loudest = 0f32;
        for g in &mut self.groups {
            let cos: Lanes = std::array::from_fn(|i| left * g.cos[i]);
            let sin: Lanes = std::array::from_fn(|i| left * g.sin[i]);
            let (mut re, mut im) = (g.re, g.im);
            for (drive, sum) in drive.iter().zip(&mut sums) {
                for i in 0..LANES {
                    let r = re[i] + g.gain_re[i] * drive;
                    let j = im[i] + g.gain_im[i] * drive;
                    re[i] = r * cos[i] - j * sin[i];
                    im[i] = r * sin[i] + j * cos[i];
                    sum[i] += im[i];
                }
            }
            (g.re, g.im) = (re, im);
            loudest = re.iter().chain(&im).fold(loudest, |m, x| m.max(x.abs()));
        }
        for (o, sum) in out.iter_mut().zip(&sums) {
            *o += sum.iter().sum::<f32>();
        }
        self.sounding = loudest > SILENT;
        if !self.sounding {
            for g in &mut self.groups {
                g.re = [0.0; LANES];
                g.im = [0.0; LANES];
            }
        }
    }
}

/// Sympathetic resonance: the strings without a damper on them answer to the notes that are played.
///
/// Each note's strings are driven by the bridge force of all other notes. What they do themselves
/// moves no further strings, so nothing can build up. This part and the soundboard are linear, so
/// it does not matter which comes first.
pub struct Resonance {
    fs: f64,
    strings: Vec<Resonator>,
    /// What each note plays, and whether it plays at all.
    parts: Vec<([f32; CHUNK], bool)>,
    random: Random,
    mix: Mix,
}

impl Resonance {
    /// `applied` is the soundboard if the notes already contain it.
    pub fn new(
        params: impl Iterator<Item = NoteParams>,
        fs: f64,
        applied: Option<&Soundboard>,
    ) -> Self {
        let strings: Vec<Resonator> = params.map(|p| Resonator::new(&p, fs, applied)).collect();
        Self {
            fs,
            parts: vec![([0.0; CHUNK], false); strings.len()],
            strings,
            random: Random::new(4),
            mix: Mix::default(),
        }
    }

    /// What already rings is left alone.
    pub fn mix(&mut self, mix: Mix) {
        self.mix = mix;
    }

    pub fn key(&mut self, index: usize, down: bool) {
        self.strings[index].damper.key(down);
    }

    /// Plucks the strings that the dampers are about to leave.
    pub fn lift(&mut self) {
        for s in &mut self.strings {
            s.lift(self.mix.pedal as f32, &mut self.random);
        }
    }

    pub fn pedal(&mut self, position: f64) {
        for s in &mut self.strings {
            s.damper.pedal(position);
        }
    }

    /// Fills `out` with all notes, the noises and what they make resonate. `play` adds note `index`
    /// to a buffer of silence, or returns false if the note does not sound.
    pub fn process(
        &mut self,
        out: &mut [f32],
        mut noises: Option<&mut Noises>,
        mut play: impl FnMut(usize, &mut [f32]) -> bool,
    ) {
        let gain = self.mix.resonance as f32;
        for out in out.chunks_mut(CHUNK) {
            let count = out.len();
            out.fill(0.0);
            for (i, (part, plays)) in self.parts.iter_mut().enumerate() {
                part.fill(0.0);
                *plays = play(i, &mut part[..count]);
                if *plays {
                    for (o, p) in out.iter_mut().zip(&*part) {
                        *o += p;
                    }
                }
            }
            let mut all = [0f32; CHUNK];
            let noisy = noises.as_mut().is_some_and(|n| n.process_add(out));
            all[..count].copy_from_slice(out);
            let any = self.parts.iter().filter(|(_, plays)| *plays).count() + usize::from(noisy);
            for (s, (part, plays)) in self.strings.iter_mut().zip(&self.parts) {
                let driven = any > usize::from(*plays) && s.damper.lifted();
                if !driven && !s.sounding {
                    continue;
                }
                let mut drive = [0f32; CHUNK];
                if driven {
                    for i in 0..CHUNK {
                        drive[i] = gain * (all[i] - part[i]);
                    }
                }
                s.process_add(&drive[..count], out, self.fs);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    /// Loudest resonance to a steady tone of 1 N at the bridge after `seconds`, with key 48's
    /// strings free or damped.
    fn answer(f: f64, seconds: f64, held: bool) -> f32 {
        let params = [48, 60].map(NoteParams::for_key);
        let mut r = Resonance::new(params.into_iter(), FS, None);
        r.key(0, held);
        let (mut peak, mut t) = (0f32, 0.0);
        for _ in 0..(seconds * FS) as usize / CHUNK {
            let (mut out, mut own) = ([0f32; CHUNK], [0f32; CHUNK]);
            r.process(&mut out, None, |i, part| {
                if i == 1 {
                    for p in part.iter_mut() {
                        *p = (TAU * f * t).cos() as f32;
                        t += 1.0 / FS;
                    }
                    own.copy_from_slice(part);
                }
                i == 1
            });
            peak = out
                .iter()
                .zip(&own)
                .fold(0.0, |m, (o, p)| m.max((o - p).abs()));
        }
        peak
    }

    #[test]
    fn free_strings_answer_at_their_partials() {
        let p = NoteParams::for_key(48);
        let at = answer(p.partial(2.0), 5.0, true);
        let between = answer(p.partial(2.0) * 1.06, 5.0, true);
        let most = transfer(p.partial(2.0)) as f32;
        assert!(at > 0.3 * most && at < 1.01 * most, "{at} at a partial");
        assert!(between < 0.05 * at, "{between} between partials");
        assert_eq!(answer(p.partial(2.0), 1.0, false), 0.0);
    }
}
