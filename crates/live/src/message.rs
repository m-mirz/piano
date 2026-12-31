//! What the player does, on its way to the audio thread.
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Message {
    /// Key and MIDI velocity, 1..=127.
    On(u8, u8),
    Off(u8),
    /// Controller value, 0..=127.
    Pedal(u8),
    /// Plays the other engine.
    Switch,
    /// Steps of 2 dB.
    Louder,
    Softer,
    /// Opens the next room, or none after the last.
    Room,
    /// Steps of 2 dB in what the room adds.
    MoreRoom,
    LessRoom,
}

impl Message {
    fn pack(self) -> u32 {
        let (kind, a, b) = match self {
            Self::On(key, velocity) => (0, key, velocity),
            Self::Off(key) => (1, key, 0),
            Self::Pedal(value) => (2, value, 0),
            Self::Switch => (3, 0, 0),
            Self::Louder => (4, 0, 0),
            Self::Softer => (5, 0, 0),
            Self::Room => (6, 0, 0),
            Self::MoreRoom => (7, 0, 0),
            Self::LessRoom => (8, 0, 0),
        };
        u32::from_be_bytes([0, kind, a, b])
    }

    fn unpack(word: u32) -> Self {
        match word.to_be_bytes() {
            [_, 0, key, velocity] => Self::On(key, velocity),
            [_, 1, key, _] => Self::Off(key),
            [_, 2, value, _] => Self::Pedal(value),
            [_, 3, ..] => Self::Switch,
            [_, 4, ..] => Self::Louder,
            [_, 5, ..] => Self::Softer,
            [_, 6, ..] => Self::Room,
            [_, 7, ..] => Self::MoreRoom,
            _ => Self::LessRoom,
        }
    }
}

const SIZE: usize = 1024;

/// Queue that the audio thread reads without ever waiting.
pub struct Queue {
    slots: [AtomicU32; SIZE],
    read: AtomicUsize,
    /// Only senders wait for each other.
    write: Mutex<usize>,
    written: AtomicUsize,
}

impl Queue {
    pub fn new() -> Self {
        Self {
            slots: [const { AtomicU32::new(0) }; SIZE],
            read: AtomicUsize::new(0),
            write: Mutex::new(0),
            written: AtomicUsize::new(0),
        }
    }

    /// Drops the message if the audio thread has fallen `SIZE` messages behind.
    pub fn send(&self, message: Message) {
        let mut write = self.write.lock().expect("a sender panicked");
        if *write - self.read.load(Ordering::Acquire) < SIZE {
            self.slots[*write % SIZE].store(message.pack(), Ordering::Relaxed);
            *write += 1;
            self.written.store(*write, Ordering::Release);
        }
    }

    /// For the audio thread only.
    pub fn receive(&self) -> Option<Message> {
        let read = self.read.load(Ordering::Relaxed);
        if read == self.written.load(Ordering::Acquire) {
            return None;
        }
        let word = self.slots[read % SIZE].load(Ordering::Relaxed);
        self.read.store(read + 1, Ordering::Release);
        Some(Message::unpack(word))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_arrive_in_order_across_threads() {
        let all = [
            Message::On(60, 127),
            Message::Off(108),
            Message::Pedal(64),
            Message::Switch,
            Message::Louder,
            Message::Softer,
            Message::Room,
            Message::MoreRoom,
            Message::LessRoom,
        ];
        let queue = Queue::new();
        std::thread::scope(|scope| {
            scope.spawn(|| (0..900).for_each(|i| queue.send(all[i % all.len()])));
            for i in 0..900 {
                let message = loop {
                    if let Some(m) = queue.receive() {
                        break m;
                    }
                    std::thread::yield_now();
                };
                assert_eq!(message, all[i % all.len()]);
            }
        });
        assert_eq!(queue.receive(), None);
    }
}
