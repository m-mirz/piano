use crate::{FIRST_KEY, LAST_KEY};

/// The highest strings have no dampers, as they fade fast enough.
const LAST_DAMPED: u8 = 88;

/// Felt that stops a note's strings while neither its key nor the pedal is down.
#[derive(Clone, Copy, Debug)]
pub struct Damper {
    /// Decay it adds when it rests on the strings, in 1/s.
    full: f64,
    key_down: bool,
    pedal: f64,
}

impl Damper {
    pub fn new(key: u8) -> Self {
        // Plausible values: some 0.5 s until silence in the bass and 0.15 s in the treble.
        let place = f64::from(key - FIRST_KEY) / f64::from(LAST_KEY - FIRST_KEY);
        Self {
            full: if key > LAST_DAMPED {
                0.0
            } else {
                12.0 * 4f64.powf(place)
            },
            key_down: false,
            pedal: 0.0,
        }
    }

    pub fn key(&mut self, down: bool) {
        self.key_down = down;
    }

    pub fn pedal(&mut self, position: f64) {
        self.pedal = position.clamp(0.0, 1.0);
    }

    /// Whether it is at least partly off the strings.
    pub fn lifted(&self) -> bool {
        self.key_down || self.pedal > 0.0 || self.full == 0.0
    }

    /// Decay that the damper adds now, in 1/s.
    pub fn rate(&self) -> f64 {
        if self.key_down {
            0.0
        } else {
            self.full * (1.0 - self.pedal).powi(2)
        }
    }
}
