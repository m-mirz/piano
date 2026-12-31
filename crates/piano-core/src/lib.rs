//! Everything the two piano engines share.
mod hammer;
mod params;
mod pulse;
pub use hammer::{hammer_speed, Hammer, HammerParams};
pub use params::{NoteParams, FIRST_KEY, LAST_KEY};
pub use pulse::ForcePulse;

pub trait Engine {
    /// `key` is a MIDI note number, `velocity` is 0..=1.
    fn note_on(&mut self, key: u8, velocity: f64);
    /// Dampers arrive in M4; until then notes ring out.
    fn note_off(&mut self, _key: u8) {}
    /// Continuous pedal position 0..=1. Arrives in M4.
    fn pedal(&mut self, _position: f64) {}
    /// Overwrites both buffers. Must not allocate, lock or do I/O.
    fn process(&mut self, left: &mut [f32], right: &mut [f32]);
}
