//! Plays the engines from a MIDI keyboard: `live [--remote[=port]] [test] [volume-dB] [buffer-ms] [sound device]`
mod alsa;
mod chirp;
mod limiter;
mod message;
mod remote;
mod settings;

use alsa::{raise_priority, Input, Output};
use chirp::Chirp;
use engine_commuted::CommutedEngine;
use engine_modal::ModalEngine;
use limiter::Limiter;
use message::{Message, Queue};
use piano_core::{Engine, Mix, Room, FIRST_KEY, FULL_SCALE, LAST_KEY, ROOMS};
use settings::{Controls, Figures, Setting, Values, ENGINES, NO_ROOM};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

const RATE: u32 = 48_000;
const BLOCK: usize = 32;
/// In milliseconds. Dense playing needs about 2, the rest is for interruptions by other programs.
const DEFAULT_BUFFER: f64 = 5.0;
/// Bridge force in newtons to full scale at 0 dB.
const OUTPUT_GAIN: f32 = 1.0 / FULL_SCALE as f32;
/// Blocks for which an engine that is no longer played fades: 10 seconds.
const FADE: u32 = 10 * RATE / BLOCK as u32;
/// Share of the way to a new volume per block, so that it does not crackle: some 10 ms.
const GLIDE: f32 = BLOCK as f32 / 480.0;

/// Between looks for changed settings to show in the terminal.
const SHOW: Duration = Duration::from_millis(200);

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
    /// Exponent of the velocity.
    touch: f64,
    mix: Mix,
    volume: Glide,
    rooms: [Room; ROOMS.len()],
    room_level: Glide,
    limiter: Limiter,
}

/// A gain on its way to a new value.
struct Glide {
    now: f32,
    target: f32,
}

impl Glide {
    fn new(gain: f32) -> Self {
        Self {
            now: gain,
            target: gain,
        }
    }

    /// Gains at the start and at the end of the next block.
    fn step(&mut self) -> (f32, f32) {
        let start = self.now;
        self.now += GLIDE * (self.target - self.now);
        (start, self.now)
    }
}

/// Gain for a level in tenths of a decibel.
fn gain(level: i16) -> f64 {
    10f64.powf(f64::from(level) / 200.0)
}

impl Player {
    /// Plays `engine` with the first `values`. `built` brings the other one.
    fn new(engine: AnyEngine, built: Receiver<AnyEngine>, values: &Values) -> Self {
        let mut player = Self {
            engines: [Some(engine), None],
            built,
            fade: [0; 2],
            played: 0,
            pedal: 0.0,
            touch: 1.0,
            mix: Mix::default(),
            volume: Glide::new(0.0),
            rooms: std::array::from_fn(|i| Room::new(i, RATE.into())),
            room_level: Glide::new(0.0),
            limiter: Limiter::new(),
        };
        for (setting, &value) in Setting::ALL.into_iter().zip(values) {
            player.set(setting, value);
        }
        player.volume.now = player.volume.target;
        player.room_level.now = player.room_level.target;
        player
    }

    fn play(&mut self, act: impl FnOnce(&mut dyn Engine)) {
        if let Some(engine) = &mut self.engines[self.played] {
            act(&mut **engine);
        }
    }

    fn handle(&mut self, message: Message) {
        match message {
            Message::On(key, velocity) => {
                let velocity = (f64::from(velocity) / 127.0).powf(self.touch);
                self.play(|e| e.note_on(key, velocity));
            }
            Message::Off(key) => self.play(|e| e.note_off(key)),
            Message::Pedal(value) => {
                let position = f64::from(value) / 127.0;
                self.pedal = position;
                self.play(|e| e.pedal(position));
            }
            Message::Set(setting, value) => self.set(setting, value),
        }
    }

    fn set(&mut self, setting: Setting, value: i16) {
        match setting {
            Setting::Engine => self.switch(usize::from(value != 0)),
            Setting::Volume => self.volume.target = gain(value) as f32,
            // From 2 for a heavy touch to 1/2 for a light one.
            Setting::Touch => self.touch = 2f64.powf(-f64::from(value) / 100.0),
            Setting::Room => {
                for (i, room) in self.rooms.iter_mut().enumerate() {
                    room.open(i == value as usize);
                }
            }
            Setting::RoomLevel => self.room_level.target = gain(value) as f32,
            Setting::Resonance => self.mix.resonance = gain(value),
            Setting::KeyNoise => self.mix.keys = gain(value),
            Setting::PedalNoise => self.mix.pedal = gain(value),
        }
        for engine in self.engines.iter_mut().flatten() {
            engine.mix(self.mix);
        }
    }

    fn switch(&mut self, engine: usize) {
        if let Ok(mut engine) = self.built.try_recv() {
            engine.mix(self.mix);
            self.engines[1] = Some(engine);
        }
        if engine == self.played || self.engines[engine].is_none() {
            return;
        }
        self.play(|e| {
            (FIRST_KEY..=LAST_KEY).for_each(|key| e.note_off(key));
            e.pedal(0.0);
        });
        self.played = engine;
        let position = self.pedal;
        self.play(|e| e.pedal(position));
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
        let (_, level) = self.room_level.step();
        for room in &mut self.rooms {
            let [left, right] = &mut sum;
            room.process_add([&dry[0], &dry[1]], level, [left, right]);
        }
        let (start, end) = self.volume.step();
        for (i, frame) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let gain = (start + (end - start) * (i + 1) as f32 / BLOCK as f32) * OUTPUT_GAIN;
            for (o, channel) in frame.iter_mut().zip(&sum) {
                *o = gain * channel[i];
            }
        }
        self.limiter.process(out)
    }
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

const USAGE: &str = "usage: live [--remote[=port]] [test] [volume-dB] [buffer-ms] [sound device]";

fn main() -> Result<(), String> {
    let (flags, args): (Vec<String>, Vec<String>) =
        std::env::args().skip(1).partition(|a| a.starts_with("--"));
    let mut port = None;
    for flag in flags {
        let wanted = match flag.strip_prefix("--remote") {
            Some("") => Some(remote::DEFAULT_PORT),
            Some(port) => port.strip_prefix('=').and_then(|p| p.parse().ok()),
            None => None,
        };
        port = Some(wanted.ok_or(USAGE)?);
    }
    let mut args = args.into_iter().peekable();
    // Every key plays the same short sweep, to measure the latency.
    let test = args.next_if(|a| a == "test").is_some();
    if test && port.is_some() {
        return Err("The test has nothing to set on a remote page.".into());
    }
    let mut number = |default: f64| match args.next() {
        Some(v) => v.parse::<f64>().map_err(|_| USAGE),
        None => Ok(default),
    };
    let mut values = Controls::defaults();
    let [least, most, _, volume] = Setting::Volume.spec().range.map(f64::from);
    let volume = (10.0 * number(volume / 10.0)?).round();
    values[Setting::Volume as usize] = volume.clamp(least, most) as i16;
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
    if test {
        // The test measures the direct sound, in which a room would only disturb.
        values[Setting::Room as usize] = NO_ROOM;
    }
    let (send_engine, built) = sync_channel(1);
    let player = Player::new(engine, built, &values);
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
    let (wish, wishes) = channel();
    let controls = Arc::new(Controls::new(values, queue.clone(), wish));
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
    let q = queue.clone();
    std::thread::spawn(move || {
        let mut send_engine = Some(send_engine);
        for engine in wishes {
            if let Some(send) = send_engine.take_if(|_| engine == 1) {
                eprintln!("Building the commuted engine. The modal one plays on ...");
                if send.send(Box::new(CommutedEngine::new(fs))).is_err() {
                    return;
                }
            }
            q.send(Message::Set(Setting::Engine, engine));
        }
    });
    if let Some(port) = port {
        let address = remote::serve(port, controls.clone())?;
        eprintln!("Remote page for this network: {address}");
    }
    let (s, c) = (status.clone(), controls.clone());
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
            c.report(Figures {
                engine,
                load: f64::from(load) / 10.0,
                dropouts: total,
                latency: 1e3 * f64::from(latency) / f64::from(RATE),
            });
            if asked || dropouts > 0 || limited > 0 || shown != Some(engine) || load > 700 {
                shown = Some(engine);
                eprintln!(
                    "{}: busiest block took {:.0} % of the buffer's time, {dropouts} dropouts, {limited} blocks turned down, latency up to {:.0} ms",
                    if test { "test" } else { ENGINES[engine as usize] },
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
    let c = controls.clone();
    std::thread::spawn(move || {
        let mut shown = values;
        let mut before = values;
        loop {
            std::thread::sleep(SHOW);
            let now = c.values();
            for (i, setting) in Setting::ALL.into_iter().enumerate() {
                // While a slider moves, only where it rests is of interest.
                if now[i] == before[i] && now[i] != shown[i] {
                    shown[i] = now[i];
                    eprintln!("{}", setting.spec().show(now[i]));
                }
            }
            before = now;
        }
    });
    let louder = |setting, by| controls.change(setting, |level| level + by);
    for line in std::io::stdin().lines() {
        match line.map_err(|e| e.to_string())?.trim() {
            "" if test => eprintln!("There is only one test sound."),
            "" => controls.change(Setting::Engine, |engine| 1 - engine),
            "+" => louder(Setting::Volume, 20),
            "-" => louder(Setting::Volume, -20),
            "r" => controls.change(Setting::Room, |room| (room + 1) % (NO_ROOM + 1)),
            "r+" => louder(Setting::RoomLevel, 20),
            "r-" => louder(Setting::RoomLevel, -20),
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
        for (mut engine, name) in engines.into_iter().zip(ENGINES) {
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
    fn every_setting_changes_the_sound() {
        let fs = f64::from(RATE);
        let soundboard = Soundboard::synthetic(fs);
        // Two keys and the pedal, with one setting changed before.
        let sound = |change: Option<(Setting, i16)>| {
            let engine = ModalEngine::with_params(
                fs,
                KEY..=KEY + 12,
                NoteParams::for_key,
                Some(&soundboard),
            );
            let (_send, built) = sync_channel(1);
            let mut player = Player::new(Box::new(engine), built, &Controls::defaults());
            if let Some((setting, value)) = change {
                player.handle(Message::Set(setting, value));
            }
            player.handle(Message::Pedal(127));
            player.handle(Message::On(KEY, 64));
            let mut sound = Vec::new();
            for _ in 0..RATE as usize / BLOCK {
                let mut out = [0f32; 2 * BLOCK];
                player.render(&mut out);
                sound.extend(out);
            }
            sound
        };
        let energy = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>();
        let usual = sound(None);
        for setting in Setting::ALL {
            // The other engine is not built here.
            if setting == Setting::Engine {
                continue;
            }
            for value in &setting.spec().range[..2] {
                let changed = sound(Some((setting, *value)));
                let difference: Vec<f32> = changed.iter().zip(&usual).map(|(a, b)| a - b).collect();
                let difference = 10.0 * (energy(&difference) / energy(&usual)).log10();
                let level = 10.0 * (energy(&changed) / energy(&usual)).log10();
                println!(
                    "{setting:?} {value}: level {level:+.1} dB, difference {difference:.1} dB"
                );
                assert!(difference > -60.0, "{setting:?} {value}: {difference} dB");
            }
        }
    }

    #[test]
    fn dampers_do_not_click() {
        let fs = f64::from(RATE);
        for name in ENGINES {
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
