//! Modal strings: one exactly discretised damped resonator per partial and string, struck by a felt
//! hammer.
use piano_core::{
    hammer_speed, partial_count, residual_force, Contact, Convolver, Damper, Engine, ForcePulse,
    Hammer, Mix, ModeStep, Noises, NoteParams, Resonance, Soundboard, Widener, FIRST_KEY, LAST_KEY,
};
use std::ops::RangeInclusive;

enum Excitation {
    None,
    /// The pulse, and samples since it started.
    Pulse(ForcePulse, usize),
    Hammer(Hammer),
}

/// Samples between looks at which modes still sound.
const CHECK: usize = 32;
/// Bridge force in newtons below which a mode is dropped, far below what can be heard.
const SILENT: f64 = 1e-5;

pub struct ModalNote {
    params: NoteParams,
    fs: f64,
    step: ModeStep,
    contact: Contact,
    /// Force on the bridge without delay, per newton on each string.
    direct: f64,
    /// Gain of the note into the soundboard.
    voicing: f64,
    // The imaginary part is the partial's force on the bridge, in newtons.
    re: Vec<f64>,
    im: Vec<f64>,
    excitation: Excitation,
    damper: Damper,
    /// What the damper leaves per sample.
    left: f64,
    /// Partials of each string, and how many up to the highest that still sounds.
    partials: usize,
    live: usize,
}

impl ModalNote {
    pub fn new(params: NoteParams, fs: f64) -> Self {
        Self::with_contact(params, fs, Contact::new(&params, fs))
    }

    fn with_contact(params: NoteParams, fs: f64, contact: Contact) -> Self {
        let partials = partial_count(&params, fs);
        let step = ModeStep::new(&params, partials, 1.0 / fs);
        let count = step.count();
        Self {
            params,
            fs,
            step,
            contact,
            direct: f64::from(params.strings) * residual_force(&params, partials),
            voicing: 1.0,
            re: vec![0.0; count],
            im: vec![0.0; count],
            excitation: Excitation::None,
            damper: Damper::new(params.key),
            left: 1.0,
            partials,
            live: 0,
        }
    }

    pub fn strike(&mut self, velocity: f64) {
        self.live = self.partials;
        self.excitation = if self.params.fixed_pulse {
            Excitation::Pulse(ForcePulse::new(&self.params, velocity), 0)
        } else {
            Excitation::Hammer(Hammer::new(
                self.params.hammer,
                hammer_speed(velocity),
                self.contact.displacement(&self.re, &self.im),
            ))
        };
    }

    /// Adds the bridge force, in newtons, to `out`. Returns false if the note is silent.
    pub fn process_add(&mut self, out: &mut [f32]) -> bool {
        let sounds = self.live > 0;
        for out in out.chunks_mut(CHECK) {
            if self.live == 0 {
                break;
            }
            for o in out.iter_mut() {
                *o += (self.voicing * self.tick()) as f32;
            }
            self.settle();
        }
        sounds
    }

    fn damp(&mut self, change: impl FnOnce(&mut Damper)) {
        change(&mut self.damper);
        self.left = (-self.damper.rate() / self.fs).exp();
    }

    /// Drops the highest modes once they are silent.
    fn settle(&mut self) {
        if !matches!(self.excitation, Excitation::None) {
            return;
        }
        let mut live = 0;
        let strings = self.re.chunks_exact(self.partials);
        for (re, im) in strings.zip(self.im.chunks_exact(self.partials)) {
            let (re, im) = (&re[..self.live], &im[..self.live]);
            let sounds = |(re, im): (&f64, &f64)| re * re + im * im > SILENT * SILENT;
            live = live.max(re.iter().zip(im).rposition(sounds).map_or(0, |i| i + 1));
        }
        if live < self.live {
            for state in [&mut self.re, &mut self.im] {
                for string in state.chunks_exact_mut(self.partials) {
                    string[live..self.live].fill(0.0);
                }
            }
            self.live = live;
        }
    }

    fn tick(&mut self) -> f64 {
        let left = self.left;
        let (re, im) = (&mut self.re, &mut self.im);
        match &mut self.excitation {
            Excitation::None => {
                let strings = re.chunks_exact_mut(self.partials);
                let strings = strings.zip(im.chunks_exact_mut(self.partials));
                strings
                    .enumerate()
                    .map(|(i, (re, im))| {
                        let first = i * self.partials;
                        let live = self.live;
                        self.step
                            .ring(first, &mut re[..live], &mut im[..live], left)
                    })
                    .sum()
            }
            Excitation::Pulse(pulse, age) => {
                let force = pulse.at(*age as f64 / self.fs);
                *age += 1;
                self.step.push(re, im, force);
                self.step.ring(0, re, im, left) + self.direct * force
            }
            Excitation::Hammer(hammer) => {
                let (mut force, mut steps) = (0.0, 0.0);
                let add = |f| {
                    force += f;
                    steps += 1.0;
                };
                let step = &self.step;
                let ring = |re: &mut [f64], im: &mut [f64]| {
                    step.ring(0, re, im, left);
                };
                if !self.contact.tick(hammer, re, im, ring, add) {
                    self.excitation = Excitation::None;
                }
                self.im.iter().sum::<f64>() + self.direct * force / steps
            }
        }
    }
}

pub struct ModalEngine {
    first_key: u8,
    notes: Vec<ModalNote>,
    resonance: Resonance,
    noises: Option<Noises>,
    soundboard: Option<(Convolver, Widener)>,
}

impl ModalEngine {
    pub fn new(fs: f64) -> Self {
        let soundboard = Soundboard::synthetic(fs);
        Self::with_params(
            fs,
            FIRST_KEY..=LAST_KEY,
            NoteParams::for_key,
            Some(&soundboard),
        )
    }

    /// Builds only the notes of `keys`, with `params` in place of the standard table.
    /// Without a soundboard, the output is the force on the bridge in newtons.
    pub fn with_params(
        fs: f64,
        keys: RangeInclusive<u8>,
        params: impl Fn(u8) -> NoteParams,
        soundboard: Option<&Soundboard>,
    ) -> Self {
        let first_key = *keys.start();
        Self {
            first_key,
            resonance: Resonance::new(keys.clone().map(&params), fs, None),
            notes: keys
                .map(|k| {
                    let p = params(k);
                    let mut note = ModalNote::new(p, fs);
                    note.voicing = soundboard.map_or(1.0, |s| s.voicing(&p));
                    note
                })
                .collect(),
            noises: soundboard.map(|s| Noises::new(fs, s, false)),
            soundboard: soundboard.map(|s| (Convolver::new(&s.middle), Widener::new(s))),
        }
    }
}

impl Engine for ModalEngine {
    fn note_on(&mut self, key: u8, velocity: f64) {
        let index = key.checked_sub(self.first_key).map(usize::from);
        if let Some(i) = index.filter(|&i| i < self.notes.len()) {
            let note = &mut self.notes[i];
            self.resonance.key(i, true);
            note.damp(|d| d.key(true));
            note.strike(velocity);
            if let Some(noises) = &mut self.noises {
                noises.note_on(key, velocity);
            }
        }
    }

    fn note_off(&mut self, key: u8) {
        let index = key.checked_sub(self.first_key).map(usize::from);
        if let Some(i) = index.filter(|&i| i < self.notes.len()) {
            let note = &mut self.notes[i];
            self.resonance.key(i, false);
            note.damp(|d| d.key(false));
            if let Some(noises) = &mut self.noises {
                noises.note_off(key);
            }
        }
    }

    fn pedal(&mut self, position: f64) {
        if self.noises.as_mut().is_some_and(|n| n.pedal(position)) {
            self.resonance.lift();
        }
        self.resonance.pedal(position);
        for note in &mut self.notes {
            note.damp(|d| d.pedal(position));
        }
    }

    fn mix(&mut self, mix: Mix) {
        self.resonance.mix(mix);
        if let Some(noises) = &mut self.noises {
            noises.mix(mix);
        }
    }

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let notes = &mut self.notes;
        self.resonance
            .process(left, self.noises.as_mut(), |i, part| {
                notes[i].process_add(part)
            });
        if let Some((middle, widener)) = &mut self.soundboard {
            middle.process(left);
            widener.process(left, right);
        } else {
            right.copy_from_slice(left);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use piano_core::mode_displacement;
    use std::f64::consts::PI;

    const FS: f64 = 48_000.0;

    /// What a strike on a resting string did.
    struct Strike {
        /// Energy left in string and hammer, relative to the hammer's at the start.
        energy: f64,
        /// Mean frequency of the partials, weighted by power.
        centroid: f64,
        /// Bridge force of each partial at the end, without its decay.
        amplitudes: Vec<f64>,
    }

    fn strike(key: u8, velocity: f64) -> Strike {
        let p = NoteParams::for_key(key).single_string();
        strike_with(p, velocity, Contact::new(&p, FS))
    }

    fn strike_with(p: NoteParams, velocity: f64, contact: Contact) -> Strike {
        let mut s = ModalNote::with_contact(p, FS, contact);
        s.strike(velocity);
        let start = 0.5 * p.hammer.mass * hammer_speed(velocity).powi(2);
        let (mut hammer, mut time) = (0.0, 0.0);
        while let Excitation::Hammer(h) = &s.excitation {
            hammer = h.energy();
            s.tick();
            time += 1.0 / FS;
            assert!(time < 0.1, "key {}: hammer never left", p.key);
        }
        let (mut string, mut power, mut moment) = (0.0, 0.0, 0.0);
        let mut amplitudes = Vec::new();
        for (i, (re, im)) in s.re.iter().zip(&s.im).enumerate() {
            let f = p.partial((i + 1) as f64);
            let square = re * re + im * im;
            let speed = 2.0 * PI * f * mode_displacement(&p, i + 1);
            string += 0.25 * p.string_mass * speed * speed * square;
            power += square;
            moment += f * square;
            amplitudes.push(square.sqrt() * (p.decay(f) * time).exp());
        }
        Strike {
            energy: (string + hammer) / start,
            centroid: moment / power,
            amplitudes,
        }
    }

    #[test]
    fn hammer_is_stable_on_all_keys_and_brightens_with_velocity() {
        for key in FIRST_KEY..=LAST_KEY {
            let mut last = 0.0;
            for velocity in [0.0, 0.2, 0.5, 0.8, 1.0] {
                let s = strike(key, velocity);
                assert!(
                    s.energy > 0.0 && s.energy < 1.001,
                    "key {key} at {velocity}: energy {}",
                    s.energy
                );
                // Higher up the hammer stays for about a period, and nulls of its spectrum pass over
                // the second and third partials.
                if key < 72 {
                    assert!(
                        s.centroid > last,
                        "key {key} at {velocity}: centroid {} after {last}",
                        s.centroid
                    );
                }
                last = s.centroid;
            }
        }
    }

    #[test]
    fn contact_steps_are_fine_enough() {
        for key in FIRST_KEY..=LAST_KEY {
            let p = NoteParams::for_key(key).single_string();
            for velocity in [0.0, 0.2, 0.5, 0.8, 1.0] {
                let coarse = strike(key, velocity).amplitudes;
                let fine = strike_with(p, velocity, Contact::with_steps(&p, FS, 1024)).amplitudes;
                let norm: f64 = fine.iter().map(|a| a * a).sum();
                let error: f64 = coarse.iter().zip(&fine).map(|(a, b)| (a - b).powi(2)).sum();
                let error = (error / norm).sqrt();
                assert!(error < 0.01, "key {key} at {velocity}: error {error}");
            }
        }
    }

    #[test]
    fn test_notes_brighten_from_soft_to_hard() {
        for key in [21, 36, 60, 81] {
            let [soft, medium, hard] = [0.2, 0.5, 1.0].map(|v| strike(key, v).centroid);
            assert!(
                soft < medium && medium < hard,
                "key {key}: {soft} {medium} {hard}"
            );
        }
    }

    #[test]
    fn harder_strikes_are_louder_on_all_keys() {
        for key in FIRST_KEY..=LAST_KEY {
            let mut last = 0.0;
            for i in 0..=20 {
                let amplitudes = strike(key, f64::from(i) / 20.0).amplitudes;
                let power: f64 = amplitudes.iter().map(|a| a * a).sum();
                assert!(power > last, "key {key}, step {i}: {power} after {last}");
                last = power;
            }
        }
    }
}
