//! Everything the two piano engines share.
mod convolver;
mod damper;
mod fft;
mod hammer;
mod modes;
mod noises;
mod params;
mod pulse;
mod random;
mod resonance;
mod room;
mod soundboard;
mod unison;
pub use convolver::Convolver;
pub use damper::Damper;
pub use fft::{convolve, fft, inverse_real, Complex, Fft};
pub use hammer::{hammer_speed, Hammer, HammerParams};
pub use modes::{mode_displacement, partial_count, residual_force, Contact, ModeStep, Strike};
pub use noises::Noises;
pub use params::{NoteParams, FIRST_KEY, LAST_KEY};
pub use pulse::ForcePulse;
pub use resonance::Resonance;
pub use room::{Room, ROOMS};
pub use soundboard::{Soundboard, Widener};
pub use unison::{unison_modes, UnisonMode};

/// Output of an engine that counts as full scale: newtons at the bridge, where the soundboard's gain
/// is 1.
pub const FULL_SCALE: f64 = 60.0;

/// Gains that the player can change while an engine sounds. 1 is the level fitted and set by ear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mix {
    /// Knocks of keys and hammers.
    pub keys: f64,
    /// Noises of the pedal, and the ring of the strings as the dampers leave them.
    pub pedal: f64,
    /// How strongly free strings answer to the others.
    pub resonance: f64,
}

impl Default for Mix {
    fn default() -> Self {
        Self {
            keys: 1.0,
            pedal: 1.0,
            resonance: 1.0,
        }
    }
}

pub trait Engine {
    /// `key` is a MIDI note number, `velocity` is 0..=1.
    fn note_on(&mut self, key: u8, velocity: f64);
    /// Lets the damper fall unless the pedal holds it.
    fn note_off(&mut self, key: u8);
    /// Sustain pedal, from 0 (up) to 1 (down). In between, the dampers touch the strings lightly.
    fn pedal(&mut self, position: f64);
    /// Noises that already sound keep their level.
    fn mix(&mut self, mix: Mix);
    /// Overwrites both buffers. Must not allocate, lock or do I/O.
    fn process(&mut self, left: &mut [f32], right: &mut [f32]);
}
