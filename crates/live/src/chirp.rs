//! Test sound for measuring the latency with a microphone, see `analysis/latency.py`.
use piano_core::{Engine, Mix};
use std::f64::consts::PI;

/// Must match `analysis/latency.py`. The sweep stands out from the noise of the key.
const SECONDS: f64 = 0.03;
const FROM: f64 = 3000.0;
const TO: f64 = 7000.0;
/// In the engines' unit, newtons at the bridge.
const LEVEL: f64 = 90.0;

/// Plays the same short sweep for every key, however hard it is struck.
pub struct Chirp {
    samples: Vec<f32>,
    at: usize,
}

impl Chirp {
    pub fn new(fs: f64) -> Self {
        let count = (SECONDS * fs) as usize;
        let samples: Vec<f32> = (0..count)
            .map(|i| {
                let t = i as f64 / fs;
                let phase = 2.0 * PI * (FROM * t + (TO - FROM) / (2.0 * SECONDS) * t * t);
                (LEVEL * (PI * t / SECONDS).sin() * phase.sin()) as f32
            })
            .collect();
        Self { samples, at: count }
    }
}

impl Engine for Chirp {
    fn note_on(&mut self, _key: u8, _velocity: f64) {
        self.at = 0;
    }

    fn note_off(&mut self, _key: u8) {}

    fn pedal(&mut self, _position: f64) {}

    fn mix(&mut self, _mix: Mix) {}

    fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        for (l, r) in left.iter_mut().zip(right) {
            let sample = self.samples.get(self.at).copied().unwrap_or(0.0);
            self.at += 1;
            (*l, *r) = (sample, sample);
        }
    }
}
