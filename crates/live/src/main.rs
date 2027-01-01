//! Plays the engines from a MIDI keyboard: `live [test] [volume-dB] [buffer-ms] [sound device]`
mod alsa;
mod chirp;
mod limiter;
mod message;

use alsa::{raise_priority, Input, Output};
use chirp::Chirp;
use engine_commuted::CommutedEngine;
use engine_modal::ModalEngine;
use limiter::Limiter;
use message::{Message, Queue};
use piano_core::{Engine, Room, FIRST_KEY, FULL_SCALE, LAST_KEY, ROOMS};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

const RATE: u32 = 48_000;
const BLOCK: usize = 32;
/// In milliseconds. Dense playing needs about 2, the rest is for interruptions by other programs.
const DEFAULT_BUFFER: f64 = 5.0;
const NAMES: [&str; 2] = ["modal", "commuted"];
/// Bridge force in newtons to full scale at 0 dB.
const OUTPUT_GAIN: f32 = 1.0 / FULL_SCALE as f32;
/// Blocks for which an engine that is no longer played fades: 10 seconds.
const FADE: u32 = 10 * RATE / BLOCK as u32;

/// What the audio thread reports. Each is reset when it is shown.
#[derive(Default)]
struct Status {
    dropouts: AtomicU32,
    /// Largest share of the buffer's time spent on computing a block, in per mille.
    load: AtomicU32,
    /// Blocks that the limiter turned down.
    limited: AtomicU32,
    engine: AtomicU32,
    /// Longest time in frames from a message to its sound.
    latency: AtomicU32,
    /// The user wants to see the figures.
    asked: AtomicBool,
}

/// Room at the start, as an index of [`ROOMS`].
const FIRST_ROOM: usize = 1;

type AnyEngine = Box<dyn Engine + Send>;

struct Player {
    /// The second one is missing until the user first asks for it.
    engines: [Option<AnyEngine>; 2],
    /// Brings the second engine, before the message to switch to it.
    built: Receiver<AnyEngine>,
    /// Blocks left for which each engine sounds.
    fade: [u32; 2],
    played: usize,
    pedal: f64,
    volume: f32,
    rooms: [Room; ROOMS.len()],
    /// Index of the open room, or their number if all are closed.
    room: usize,
    room_gain: f32,
    limiter: Limiter,
}

impl Player {
    fn play(&mut self, act: impl FnOnce(&mut dyn Engine)) {
        if let Some(engine) = &mut self.engines[self.played] {
            act(&mut **engine);
        }
    }

    fn handle(&mut self, message: Message) {
        match message {
            Message::On(key, velocity) => {
                self.play(|e| e.note_on(key, f64::from(velocity) / 127.0));
            }
            Message::Off(key) => self.play(|e| e.note_off(key)),
            Message::Pedal(value) => {
                let position = f64::from(value) / 127.0;
                self.pedal = position;
                self.play(|e| e.pedal(position));
            }
            Message::Switch => {
                if let Ok(engine) = self.built.try_recv() {
                    self.engines[1] = Some(engine);
                }
                self.play(|e| {
                    (FIRST_KEY..=LAST_KEY).for_each(|key| e.note_off(key));
                    e.pedal(0.0);
                });
                self.played = 1 - self.played;
                let position = self.pedal;
                self.play(|e| e.pedal(position));
            }
            Message::Louder => self.volume *= 10f32.powf(0.1),
            Message::Softer => self.volume /= 10f32.powf(0.1),
            Message::Room => {
                self.room = next_room(self.room);
                for (i, room) in self.rooms.iter_mut().enumerate() {
                    room.open(i == self.room);
                }
            }
            Message::MoreRoom => self.room_gain *= 10f32.powf(0.1),
            Message::LessRoom => self.room_gain /= 10f32.powf(0.1),
        }
    }

    /// Fills `out` with interleaved samples. Returns true if the limiter turned them down.
    fn render(&mut self, out: &mut [f32; 2 * BLOCK]) -> bool {
        let mut sum = [[0f32; BLOCK]; 2];
        for (i, engine) in self.engines.iter_mut().enumerate() {
            self.fade[i] = if i == self.played {
                FADE
            } else {
                self.fade[i].saturating_sub(1)
            };
            let Some(engine) = engine else { continue };
            if self.fade[i] > 0 {
                let mut part = [[0f32; BLOCK]; 2];
                let [left, right] = &mut part;
                engine.process(left, right);
                for (s, p) in sum.as_flattened_mut().iter_mut().zip(part.as_flattened()) {
                    *s += p;
                }
            }
        }
        let dry = sum;
        for room in &mut self.rooms {
            let [left, right] = &mut sum;
            room.process_add([&dry[0], &dry[1]], self.room_gain, [left, right]);
        }
        let gain = self.volume * OUTPUT_GAIN;
        for (i, frame) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            for (o, channel) in frame.iter_mut().zip(&sum) {
                *o = gain * channel[i];
            }
        }
        self.limiter.process(out)
    }
}

fn next_room(room: usize) -> usize {
    (room + 1) % (ROOMS.len() + 1)
}

fn play(mut player: Player, mut output: Output, queue: &Queue, status: &Status) {
    if !raise_priority() {
        eprintln!("The system gives this program no priority: other programs may cause dropouts.");
    }
    let mut out = [0f32; 2 * BLOCK];
    let time = output.sizes().0 as f64 / f64::from(RATE);
    loop {
        let start = Instant::now();
        while let Some(message) = queue.receive() {
            player.handle(message);
        }
        let limited = player.render(&mut out);
        let load = (1000.0 * start.elapsed().as_secs_f64() / time) as u32;
        status.load.fetch_max(load, Ordering::Relaxed);
        status.engine.store(player.played as u32, Ordering::Relaxed);
        status
            .limited
            .fetch_add(u32::from(limited), Ordering::Relaxed);
        match output.write(&out) {
            Ok(dropped) => {
                // Everything still to be heard, a block in the limiter, and one that the message may
                // have waited for.
                if let Some(delay) = output.delay() {
                    let latency = delay + 2 * BLOCK as u32;
                    status.latency.fetch_max(latency, Ordering::Relaxed);
                }
                status
                    .dropouts
                    .fetch_add(u32::from(dropped), Ordering::Relaxed);
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1).peekable();
    // Every key plays the same short sweep, to measure the latency.
    let test = args.next_if(|a| a == "test").is_some();
    let mut number = |default: f64| match args.next() {
        Some(v) => v
            .parse()
            .map_err(|_| "usage: live [test] [volume-dB] [buffer-ms] [sound device]"),
        None => Ok(default),
    };
    let volume = number(-10.0)?;
    // A longer buffer bridges longer interruptions, but keys respond later.
    let buffer = number(DEFAULT_BUFFER)?.clamp(2.0, 200.0);
    let device = args.next().unwrap_or_else(|| "default".into());

    let fs = RATE.into();
    let engine: AnyEngine = if test {
        eprintln!("Test: every key plays the same short sweep.");
        Box::new(Chirp::new(fs))
    } else {
        eprintln!("Building the modal engine ...");
        Box::new(ModalEngine::new(fs))
    };
    let (send_engine, built) = sync_channel(1);
    // The test measures the direct sound, in which a room would only disturb.
    let mut room = if test { ROOMS.len() } else { FIRST_ROOM };
    let player = Player {
        engines: [Some(engine), None],
        built,
        fade: [0; 2],
        played: 0,
        pedal: 0.0,
        volume: 10f32.powf(volume as f32 / 20.0),
        rooms: std::array::from_fn(|i| {
            let mut r = Room::new(i, fs);
            r.open(i == room);
            r
        }),
        room,
        room_gain: 1.0,
        limiter: Limiter::new(),
    };
    let output = Output::open(&device, RATE, 1e-3 * buffer)?;
    let (buffer, period) = output.sizes();
    let mut input = Input::open()?;
    let names = input.connect_all();
    if names.is_empty() {
        eprintln!("No MIDI keyboard yet. Connect one at any time.");
    }
    for name in names {
        eprintln!("Connected to {name}");
    }
    eprintln!(
        "Buffer {:.1} ms, in periods of {:.1} ms.",
        1e3 * buffer as f64 / f64::from(RATE),
        1e3 * period as f64 / f64::from(RATE)
    );
    eprintln!(
        "Enter switches the engine. Before Enter, + or - changes the volume, r the room, r+ or r- how much of it is heard, s shows how it runs, q quits."
    );

    let queue = Arc::new(Queue::new());
    let status = Arc::new(Status::default());
    let (q, s) = (queue.clone(), status.clone());
    std::thread::spawn(move || play(player, output, &q, &s));
    let q = queue.clone();
    std::thread::spawn(move || loop {
        let connected = |name: &str| eprintln!("Connected to {name}");
        if let Err(e) = input.receive(|m| q.send(m), connected) {
            eprintln!("{e}");
            return;
        }
    });
    let s = status.clone();
    std::thread::spawn(move || {
        let start = Instant::now();
        let mut total = 0;
        let mut shown = None;
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let engine = s.engine.load(Ordering::Relaxed);
            let load = s.load.swap(0, Ordering::Relaxed);
            let dropouts = s.dropouts.swap(0, Ordering::Relaxed);
            let limited = s.limited.swap(0, Ordering::Relaxed);
            let latency = s.latency.swap(0, Ordering::Relaxed);
            let asked = s.asked.swap(false, Ordering::Relaxed);
            total += dropouts;
            if asked || dropouts > 0 || limited > 0 || shown != Some(engine) || load > 700 {
                shown = Some(engine);
                eprintln!(
                    "{}: busiest block took {:.0} % of the buffer's time, {dropouts} dropouts, {limited} blocks turned down, latency up to {:.0} ms",
                    if test { "test" } else { NAMES[engine as usize] },
                    f64::from(load) / 10.0,
                    1e3 * f64::from(latency) / f64::from(RATE)
                );
            }
            if asked {
                let minutes = start.elapsed().as_secs_f64() / 60.0;
                eprintln!("{total} dropouts in the {minutes:.1} minutes since the start.");
            }
        }
    });
    let mut second = false;
    for line in std::io::stdin().lines() {
        match line.map_err(|e| e.to_string())?.trim() {
            "" if test => eprintln!("There is only one test sound."),
            "" => {
                if !second {
                    second = true;
                    eprintln!("Building the commuted engine. The modal one plays on ...");
                    let engine = Box::new(CommutedEngine::new(fs));
                    send_engine
                        .send(engine)
                        .map_err(|_| "the sound has stopped")?;
                }
                queue.send(Message::Switch);
            }
            "+" => queue.send(Message::Louder),
            "-" => queue.send(Message::Softer),
            "r" => {
                room = next_room(room);
                eprintln!("Room: {}", ROOMS.get(room).unwrap_or(&"none"));
                queue.send(Message::Room);
            }
            "r+" => queue.send(Message::MoreRoom),
            "r-" => queue.send(Message::LessRoom),
            "s" => status.asked.store(true, Ordering::Relaxed),
            "q" => break,
            other => eprintln!("Unknown command {other}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use piano_core::{NoteParams, Soundboard};

    const KEY: u8 = 48;

    /// Loudest sample of the next half second.
    fn peak(engine: &mut dyn Engine) -> f32 {
        let (mut left, mut right) = ([0.0; BLOCK], [0.0; BLOCK]);
        let mut peak = 0f32;
        for _ in 0..RATE as usize / 2 / BLOCK {
            engine.process(&mut left, &mut right);
            peak = left.iter().fold(peak, |m, x| m.max(x.abs()));
        }
        peak
    }

    #[test]
    fn dampers_follow_key_and_pedal() {
        let fs = f64::from(RATE);
        let soundboard = Soundboard::synthetic(fs);
        let (keys, board) = (KEY..=KEY, Some(&soundboard));
        let engines: [Box<dyn Engine>; 2] = [
            Box::new(ModalEngine::with_params(
                fs,
                keys.clone(),
                NoteParams::for_key,
                board,
            )),
            Box::new(CommutedEngine::with_params(
                fs,
                keys,
                NoteParams::for_key,
                board,
            )),
        ];
        for (mut engine, name) in engines.into_iter().zip(NAMES) {
            engine.note_on(KEY, 0.5);
            let struck = peak(&mut *engine);
            let held = peak(&mut *engine);
            engine.pedal(1.0);
            engine.note_off(KEY);
            let pedalled = peak(&mut *engine);
            engine.pedal(0.0);
            peak(&mut *engine);
            let damped = peak(&mut *engine);
            for _ in 0..8 {
                peak(&mut *engine);
            }
            let silent = peak(&mut *engine);
            assert!(held > 0.1 * struck, "{name}: {held} after {struck}");
            assert!(pedalled > 0.3 * held, "{name}: {pedalled} after {held}");
            assert!(damped < 0.01 * struck, "{name}: {damped} after {struck}");
            assert!(silent == 0.0, "{name}: {silent} never stops");
        }
    }

    #[test]
    fn dampers_do_not_click() {
        let fs = f64::from(RATE);
        for name in NAMES {
            // Largest step between samples, less what a smooth wave has, over 5 ms.
            let roughness = |release: bool| {
                let mut engine: Box<dyn Engine> = if name == "modal" {
                    Box::new(ModalEngine::with_params(
                        fs,
                        KEY..=KEY,
                        NoteParams::for_key,
                        None,
                    ))
                } else {
                    Box::new(CommutedEngine::with_params(
                        fs,
                        KEY..=KEY,
                        NoteParams::for_key,
                        None,
                    ))
                };
                engine.note_on(KEY, 0.5);
                peak(&mut *engine);
                if release {
                    engine.note_off(KEY);
                }
                let (mut left, mut right) = ([0.0; 2 * BLOCK], [0.0; 2 * BLOCK]);
                engine.process(&mut left, &mut right);
                left.windows(4)
                    .map(|x| (x[3] - 3.0 * x[2] + 3.0 * x[1] - x[0]).abs())
                    .fold(0f32, f32::max)
            };
            let (held, released) = (roughness(false), roughness(true));
            assert!(released < 1.2 * held, "{name}: {released} after {held}");
        }
    }
}
