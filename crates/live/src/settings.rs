//! What can be changed while playing, from the terminal and from the remote page.
use crate::message::{Message, Queue};
use piano_core::ROOMS;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Setting {
    Engine,
    Volume,
    Touch,
    Room,
    RoomLevel,
    Resonance,
    KeyNoise,
    PedalNoise,
}

const COUNT: usize = 8;
/// In tenths of each setting's unit, in the order of [`Setting::ALL`].
pub type Values = [i16; COUNT];

pub struct Spec {
    /// For the remote page's requests.
    pub name: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    /// Smallest and largest value, step and default, in tenths.
    pub range: [i16; 4],
    /// Names of the values 0, 1, ... if it is a choice. These are not in tenths.
    pub choices: &'static [&'static str],
}

pub const ENGINES: [&str; 2] = ["modal", "commuted"];
/// The last one closes all rooms.
const ROOM_CHOICES: [&str; ROOMS.len() + 1] = [ROOMS[0], ROOMS[1], ROOMS[2], "none"];
pub const NO_ROOM: i16 = ROOMS.len() as i16;

impl Setting {
    pub const ALL: [Self; COUNT] = [
        Self::Engine,
        Self::Volume,
        Self::Touch,
        Self::Room,
        Self::RoomLevel,
        Self::Resonance,
        Self::KeyNoise,
        Self::PedalNoise,
    ];

    pub fn spec(self) -> Spec {
        let level = |name, label| Spec {
            name,
            label,
            unit: "dB",
            range: [-200, 120, 5, 0],
            choices: &[],
        };
        match self {
            Self::Engine => Spec {
                name: "engine",
                label: "Engine",
                unit: "",
                range: [0, 1, 1, 0],
                choices: &ENGINES,
            },
            Self::Volume => Spec {
                name: "volume",
                label: "Volume",
                unit: "dB",
                range: [-600, 100, 5, -100],
                choices: &[],
            },
            // Above 0, soft strikes get louder.
            Self::Touch => Spec {
                name: "touch",
                label: "Touch, heavy to light",
                unit: "",
                range: [-100, 100, 5, 0],
                choices: &[],
            },
            Self::Room => Spec {
                name: "room",
                label: "Room",
                unit: "",
                range: [0, NO_ROOM, 1, 1],
                choices: &ROOM_CHOICES,
            },
            Self::RoomLevel => level("room-level", "Amount of room"),
            Self::Resonance => level("resonance", "Resonance of free strings"),
            Self::KeyNoise => level("key-noise", "Knocks of keys"),
            Self::PedalNoise => level("pedal-noise", "Noises of the pedal"),
        }
    }
}

impl Spec {
    /// `value` as the player reads it, such as "Volume: -10.0 dB".
    pub fn show(&self, value: i16) -> String {
        let value = match self.choices.get(value as usize) {
            Some(&choice) => choice.into(),
            None => format!("{:+.1} {}", f64::from(value) / 10.0, self.unit),
        };
        format!("{}: {}", self.label, value.trim_end())
    }
}

/// Figures of the running program, renewed every second.
#[derive(Clone, Default, PartialEq)]
pub struct Figures {
    /// Index of the engine that plays, which may still be another than the chosen one.
    pub engine: u32,
    /// Of the buffer's time, in per cent.
    pub load: f64,
    /// Since the start.
    pub dropouts: u32,
    /// In milliseconds.
    pub latency: f64,
}

/// The settings as all who show or change them see them. The audio thread gets each change as a
/// message and never waits for this.
pub struct Controls {
    values: Mutex<Values>,
    figures: Mutex<Figures>,
    queue: Arc<Queue>,
    /// To the thread that builds an engine before it is played.
    engine: Sender<i16>,
}

impl Controls {
    /// The audio thread has to know the first `values` already.
    pub fn new(values: Values, queue: Arc<Queue>, engine: Sender<i16>) -> Self {
        Self {
            values: Mutex::new(values),
            figures: Mutex::default(),
            queue,
            engine,
        }
    }

    pub fn defaults() -> Values {
        Setting::ALL.map(|s| s.spec().range[3])
    }

    pub fn values(&self) -> Values {
        *lock(&self.values)
    }

    /// Values out of range are moved to its nearest end.
    pub fn set(&self, setting: Setting, value: i16) {
        self.change(setting, |_| value);
    }

    pub fn change(&self, setting: Setting, new: impl FnOnce(i16) -> i16) {
        // Held until the message is sent, so that the last value is also the last message.
        let mut values = lock(&self.values);
        let [least, most, ..] = setting.spec().range;
        let old = values[setting as usize];
        let value = new(old).clamp(least, most);
        if value == old {
            return;
        }
        values[setting as usize] = value;
        if setting == Setting::Engine {
            // Fails only while the program ends.
            let _ = self.engine.send(value);
        } else {
            self.queue.send(Message::Set(setting, value));
        }
    }

    pub fn figures(&self) -> Figures {
        lock(&self.figures).clone()
    }

    pub fn report(&self, figures: Figures) {
        *lock(&self.figures) = figures;
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().expect("no thread panics with the lock")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::channel;

    #[test]
    fn settings_are_in_order_and_start_in_range() {
        for (i, setting) in Setting::ALL.into_iter().enumerate() {
            assert_eq!(setting as usize, i);
            let Spec { range, choices, .. } = setting.spec();
            let [least, most, step, default] = range;
            assert!(step > 0 && (least..=most).contains(&default));
            assert!(choices.is_empty() || choices.len() == most as usize + 1);
        }
    }

    #[test]
    fn values_are_shown_with_their_unit_or_name() {
        let show = |setting: Setting, value| setting.spec().show(value);
        assert_eq!(show(Setting::Volume, -125), "Volume: -12.5 dB");
        assert_eq!(show(Setting::Touch, 20), "Touch, heavy to light: +2.0");
        assert_eq!(show(Setting::Room, NO_ROOM), "Room: none");
    }

    #[test]
    fn changes_reach_the_audio_thread_once_and_in_range() {
        let queue = Arc::new(Queue::new());
        let (send, engine) = channel();
        let controls = Controls::new(Controls::defaults(), queue.clone(), send);
        controls.set(Setting::Volume, 5_000);
        controls.set(Setting::Volume, 5_000);
        assert_eq!(queue.receive(), Some(Message::Set(Setting::Volume, 100)));
        controls.set(Setting::Engine, 1);
        assert_eq!(queue.receive(), None, "the engine has to be built first");
        assert_eq!(engine.try_recv(), Ok(1));
        assert_eq!(controls.values()[Setting::Engine as usize], 1);
    }
}
