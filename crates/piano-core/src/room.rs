use std::f64::consts::TAU;

/// A box with a piano and a listener in it.
struct Space {
    /// Length, width and height in metres.
    size: [f64; 3],
    piano: [f64; 3],
    listener: [f64; 3],
    /// Time in seconds in which the reverberation fades by 60 dB, at low and middle frequencies and
    /// at [`HIGH`].
    fades: [f64; 2],
    /// Time in seconds before the reverberation starts, which sets it apart from the notes.
    gap: f64,
    /// Energy of all that the room adds, relative to the direct sound, in dB, for a sound with little
    /// above [`BRIGHT`]. Less than at a
    /// listener's place in a real room, as in recordings with close microphones.
    level: f64,
}

const SPACES: [Space; ROOMS.len()] = [
    Space {
        size: [6.5, 4.6, 2.8],
        piano: [2.0, 1.7, 1.0],
        listener: [4.4, 2.6, 1.3],
        fades: [0.5, 0.4],
        gap: 0.006,
        level: -3.5,
    },
    Space {
        size: [17.0, 11.0, 6.5],
        piano: [4.0, 5.0, 1.0],
        listener: [8.5, 6.0, 1.6],
        fades: [1.5, 1.1],
        gap: 0.022,
        level: -2.5,
    },
    Space {
        size: [38.0, 21.0, 15.0],
        piano: [7.0, 9.8, 1.0],
        listener: [16.0, 11.2, 1.8],
        fades: [2.4, 1.5],
        gap: 0.032,
        level: -1.5,
    },
];
/// Names of the rooms, by size.
pub const ROOMS: [&str; 3] = ["room", "chamber", "hall"];

const HIGH: f64 = 6000.0;
const SOUND_SPEED: f64 = 343.0;
/// Below this frequency in Hz the room gets less sound, as low notes blur easily.
const LOW: f64 = 160.0;
/// Above this frequency in Hz the reverberation gets more sound, up to 1 + [`AIR`] times, which
/// makes it airy.
const BRIGHT: f64 = 2500.0;
const AIR: f32 = 1.0;
/// The delay lines grow and shrink by up to this many samples, each at its own rate of about
/// [`DRIFT_RATE`] Hz, so that the sound floats. Pitch changes by less than 2 cents.
const DRIFT: f32 = 10.0;
const DRIFT_RATE: f64 = 0.5;
/// Distance in metres between the two points where the room is heard.
const EARS: f64 = 0.5;

/// Gain of the first echoes. They merge with the notes, and only what follows is heard as a room.
const EARLY: f64 = 0.3;

const LINES: usize = 16;
type Lines = [f32; LINES];

/// Spreads each echo into many.
struct Diffuser {
    line: Vec<f32>,
    position: usize,
}

impl Diffuser {
    fn tick(&mut self, x: f32) -> f32 {
        const SPREAD: f32 = 0.6;
        let old = self.line[self.position];
        let new = x + SPREAD * old;
        self.line[self.position] = new;
        self.position = (self.position + 1) % self.line.len();
        old - SPREAD * new
    }
}

/// The echoes of a room. The first ones follow from its shape. Then sound runs round in delay lines
/// that are mixed without loss, so that echoes soon become dense, and fades as in the room.
pub struct Room {
    /// Past input, a ring, and the echoes: delay in samples and gain for each ear.
    past: Vec<f32>,
    now: usize,
    echoes: [Vec<(usize, f32)>; 2],
    diffusers: [Vec<Diffuser>; 2],
    /// Holds the input back until the reverberation starts.
    gaps: [Vec<f32>; 2],
    gap_position: usize,
    dull: [f32; 2],
    dull_share: f32,
    lines: Vec<Vec<f32>>,
    /// Phase of each line's drift, as a point on a circle, and its turn per sample.
    drift: [Lines; 2],
    turn: [Lines; 2],
    positions: [usize; LINES],
    /// Mean delay of each line in samples.
    lengths: Lines,
    // Loss per round: a gain and a low-pass of first order.
    gain: Lines,
    pole: Lines,
    lowpass: Lines,
    // High-pass of the input.
    keep: f32,
    slow: [f32; 2],
    level: f32,
    /// Gain of the input, now and where it is heading.
    open: f32,
    target: f32,
    approach: f32,
    sounding: bool,
}

/// What the room adds in newtons below which it is silent, far below what can be heard.
const SILENT: f32 = 1e-5;

impl Room {
    /// Room `index` of [`ROOMS`]. It is closed at first.
    pub fn new(index: usize, fs: f64) -> Self {
        let space = &SPACES[index];
        let [length, width, height] = space.size;
        let volume = length * width * height;
        let surface = 2.0 * (length * width + width * height + height * length);
        // Mean time between two reflections of a ray.
        let mean = 4.0 * volume / surface / SOUND_SPEED;

        let mut used = Vec::new();
        // No two alike, and primes, so that echoes do not coincide.
        let mut prime = |seconds: f64| {
            let mut n = (seconds * fs) as usize;
            while used.contains(&n)
                || (2..)
                    .take_while(|d| d * d <= n)
                    .any(|d| n.is_multiple_of(d))
            {
                n += 1;
            }
            used.push(n);
            n
        };
        let lengths: Vec<usize> = (0..LINES)
            // Short lines alone would ring at few frequencies.
            .map(|i| prime(mean.max(0.012) * 0.6 * 4.5f64.powf(i as f64 / (LINES - 1) as f64)))
            .collect();
        let diffusers = [1.0, 1.13].map(|by| {
            [0.0021, 0.0034, 0.0056, 0.0087]
                .iter()
                .map(|t| Diffuser {
                    line: vec![0.0; prime(by * t)],
                    position: 0,
                })
                .collect()
        });
        let (mut gain, mut pole) = ([0.0; LINES], [0.0; LINES]);
        for (i, &n) in lengths.iter().enumerate() {
            let [low, high] = space.fades.map(|t| 10f64.powf(-3.0 * n as f64 / fs / t));
            gain[i] = low as f32;
            pole[i] = lowpass(high / low, TAU * HIGH / fs) as f32;
        }

        // The walls lose per reflection what makes sound fade as given.
        let wall = 10f64.powf(-3.0 * mean / space.fades[0]);
        let ears = [-0.5, 0.5].map(|side| echoes(space, side * EARS, wall));
        let echoes = ears.map(|ear| {
            ear.iter()
                .map(|&(delay, gain)| ((delay * fs) as usize, gain as f32))
                .collect::<Vec<_>>()
        });
        let longest = echoes.iter().flatten().map(|e| e.0).max().unwrap_or(0);

        let mut room = Self {
            past: vec![0.0; longest + 1],
            now: 0,
            echoes,
            diffusers,
            gaps: std::array::from_fn(|_| vec![0.0; (space.gap * fs) as usize]),
            gap_position: 0,
            dull: [0.0; 2],
            dull_share: (1.0 - (-TAU * BRIGHT / fs).exp()) as f32,
            // Room for the drift, and for one more sample to interpolate.
            lines: lengths
                .iter()
                .map(|&n| vec![0.0; n + DRIFT as usize + 2])
                .collect(),
            drift: [
                std::array::from_fn(|i| (2.4 * i as f32).cos()),
                std::array::from_fn(|i| (2.4 * i as f32).sin()),
            ],
            turn: [f64::cos, f64::sin].map(|part| {
                std::array::from_fn(|i| {
                    let rate = DRIFT_RATE * (0.7 + 0.6 * i as f64 / LINES as f64);
                    part(TAU * rate / fs) as f32
                })
            }),
            positions: [0; LINES],
            lengths: std::array::from_fn(|i| lengths[i] as f32),
            gain,
            pole,
            lowpass: [0.0; LINES],
            keep: (-TAU * LOW / fs).exp() as f32,
            slow: [0.0; 2],
            level: 1.0,
            open: 1.0,
            target: 1.0,
            approach: (1.0 - (-1.0 / (0.03 * fs)).exp()) as f32,
            sounding: false,
        };
        let energy = room.answer((3.0 * space.fades[0] * fs) as usize);
        room.level = (10f64.powf(space.level / 10.0) / energy).sqrt() as f32;
        room.clear();
        (room.open, room.target) = (0.0, 0.0);
        room
    }

    /// Mean energy that both channels get from a pulse with little above [`BRIGHT`], relative to its own.
    fn answer(&mut self, samples: usize) -> f64 {
        let (mut energy, mut own, mut x) = (0.0, 0.0, 1f32);
        for _ in 0..samples {
            own += f64::from(x).powi(2);
            energy += self
                .tick([x; 2])
                .iter()
                .map(|&y| f64::from(y).powi(2) / 2.0)
                .sum::<f64>();
            x *= 1.0 - self.dull_share;
        }
        energy / own
    }

    /// Lets sound in or not. What is inside fades as in the room.
    pub fn open(&mut self, open: bool) {
        self.target = if open { 1.0 } else { 0.0 };
    }

    /// Adds what the room makes of `input`, times `gain`, to `out`.
    pub fn process_add(&mut self, input: [&[f32]; 2], gain: f32, out: [&mut [f32]; 2]) {
        let any = input.iter().any(|x| x.iter().any(|&x| x.abs() > SILENT));
        if self.target == 0.0 && self.open < 1e-4 {
            self.open = 0.0;
        }
        let fed = any && (self.open > 0.0 || self.target > 0.0);
        if !fed && !self.sounding {
            self.open = self.target;
            return;
        }
        let mut loudest = 0f32;
        // Rounding must not let the drift grow or fade.
        for i in 0..LINES {
            let size = self.drift[0][i].hypot(self.drift[1][i]);
            self.drift.iter_mut().for_each(|d| d[i] /= size);
        }
        let [left, right] = out;
        for (i, (l, r)) in left.iter_mut().zip(right).enumerate() {
            self.open += self.approach * (self.target - self.open);
            let [a, b] = self.tick(input.map(|x| self.open * x[i]));
            *l += gain * a;
            *r += gain * b;
        }
        for line in &self.lowpass {
            loudest = loudest.max(line.abs());
        }
        // All that is still on its way counts, also what has not reached the lines yet.
        let holds = |x: &Vec<f32>| x.iter().any(|x| x.abs() > SILENT);
        self.sounding = fed
            || loudest > SILENT
            || self.lines.iter().any(holds)
            || self.gaps.iter().any(holds)
            || holds(&self.past)
            || self.diffusers.iter().flatten().any(|d| holds(&d.line));
        if !self.sounding {
            self.clear();
        }
    }

    fn clear(&mut self) {
        self.past.fill(0.0);
        self.lines.iter_mut().for_each(|l| l.fill(0.0));
        for d in self.diffusers.iter_mut().flatten() {
            d.line.fill(0.0);
        }
        self.gaps.iter_mut().for_each(|g| g.fill(0.0));
        self.lowpass = [0.0; LINES];
        self.dull = [0.0; 2];
        self.slow = [0.0; 2];
        self.sounding = false;
    }

    fn tick(&mut self, input: [f32; 2]) -> [f32; 2] {
        let mut x = input;
        for (x, slow) in x.iter_mut().zip(&mut self.slow) {
            *slow += (1.0 - self.keep) * (*x - *slow);
            *x -= *slow;
        }
        self.now = (self.now + 1) % self.past.len();
        self.past[self.now] = 0.5 * (x[0] + x[1]);
        let size = self.past.len();
        let mut out = [0f32; 2];
        for (out, echoes) in out.iter_mut().zip(&self.echoes) {
            for &(delay, gain) in echoes {
                let at = self.now + size - delay;
                *out += gain * self.past[if at >= size { at - size } else { at }];
            }
        }

        for (i, x) in x.iter_mut().enumerate() {
            std::mem::swap(x, &mut self.gaps[i][self.gap_position]);
            self.dull[i] += self.dull_share * (*x - self.dull[i]);
            *x += AIR * (*x - self.dull[i]);
            *x = self.diffusers[i].iter_mut().fold(*x, |x, d| d.tick(x));
        }
        self.gap_position = (self.gap_position + 1) % self.gaps[0].len();
        let [cos, sin] = &mut self.drift;
        for i in 0..LINES {
            let (c, s) = (self.turn[0][i], self.turn[1][i]);
            (cos[i], sin[i]) = (c * cos[i] - s * sin[i], s * cos[i] + c * sin[i]);
        }
        let mut waves: Lines = std::array::from_fn(|i| {
            let line = &self.lines[i];
            let delay = self.lengths[i] + DRIFT * self.drift[1][i];
            let whole = delay as usize;
            let part = delay - whole as f32;
            let at = |delay: usize| {
                let at = self.positions[i] + line.len() - delay;
                line[if at >= line.len() {
                    at - line.len()
                } else {
                    at
                }]
            };
            at(whole) + part * (at(whole + 1) - at(whole))
        });
        for i in 0..LINES {
            let damped = self.gain[i] * waves[i];
            self.lowpass[i] = damped + self.pole[i] * (self.lowpass[i] - damped);
            waves[i] = self.lowpass[i];
            out[i % 2] += if i % 4 < 2 { waves[i] } else { -waves[i] };
        }
        mix(&mut waves);
        for (i, wave) in waves.iter().enumerate() {
            let line = &mut self.lines[i];
            line[self.positions[i]] = wave + 0.35 * x[i % 2];
            self.positions[i] = (self.positions[i] + 1) % line.len();
        }
        out.map(|y| self.level * y)
    }
}

/// Spreads each line over all, and keeps the energy (Hadamard matrix).
fn mix(x: &mut Lines) {
    let mut half = LINES / 2;
    while half > 0 {
        for block in x.chunks_exact_mut(2 * half) {
            let (a, b) = block.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half /= 2;
    }
    x.iter_mut().for_each(|x| *x *= 0.25);
}

/// Pole of a low-pass of first order with gain 1 at 0 Hz and `gain` at `w` rad/sample.
fn lowpass(gain: f64, w: f64) -> f64 {
    let square = gain * gain;
    if square >= 1.0 {
        return 0.0;
    }
    // (1 - p)^2 = gain^2 (1 - 2 p cos w + p^2)
    let half = (1.0 - square * w.cos()) / (1.0 - square);
    half - (half * half - 1.0).sqrt()
}

/// Delay after the direct sound, in seconds, and gain relative to it, for up to two reflections.
/// Each comes straight from a mirror image of the piano.
fn echoes(space: &Space, side: f64, wall: f64) -> Vec<(f64, f64)> {
    let ear = [
        space.listener[0],
        space.listener[1] + side,
        space.listener[2],
    ];
    let distance = |image: [f64; 3]| {
        (0..3)
            .map(|d| (image[d] - ear[d]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let direct = distance(space.piano);
    // Image `n` along one dimension has been reflected |n| times.
    let place = |d: usize, n: i32| {
        let (size, x) = (space.size[d], space.piano[d]);
        let shift = f64::from(n) * size;
        if n % 2 == 0 {
            shift + x
        } else {
            shift + size - x
        }
    };
    let mut echoes = Vec::new();
    for x in -2..=2i32 {
        for y in -2..=2i32 {
            for z in -2..=2i32 {
                let count = x.abs() + y.abs() + z.abs();
                if (1..=2).contains(&count) {
                    let d = distance([place(0, x), place(1, y), place(2, z)]);
                    let delay = (d - direct) / SOUND_SPEED;
                    echoes.push((delay, EARLY * wall.powi(count) * direct / d));
                }
            }
        }
    }
    echoes
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48_000.0;

    /// Response to an impulse after the room is open.
    fn response(index: usize, seconds: f64) -> Vec<[f32; 2]> {
        let mut room = Room::new(index, FS);
        room.open(true);
        room.open = 1.0;
        (0..(seconds * FS) as usize)
            .map(|i| room.tick([if i == 0 { 1.0 } else { 0.0 }; 2]))
            .collect()
    }

    #[test]
    fn rooms_fade_as_given() {
        for (index, space) in SPACES.iter().enumerate() {
            let fade = space.fades[0];
            let r = response(index, 1.5 * fade);
            let energy = |from: f64, to: f64| {
                r[(from * FS) as usize..(to * FS) as usize]
                    .iter()
                    .flatten()
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>()
            };
            let early = energy(0.2 * fade, 0.3 * fade);
            let late = energy(0.7 * fade, 0.8 * fade);
            let decibels = 10.0 * (early / late).log10();
            // High frequencies fade faster, so the whole does too.
            assert!(
                (28.0..45.0).contains(&decibels),
                "{}: {decibels} dB in half the time",
                ROOMS[index]
            );
            let mut room = Room::new(index, FS);
            (room.open, room.target) = (1.0, 1.0);
            let all = 10.0 * room.answer((2.0 * fade * FS) as usize).log10();
            assert!(
                (all - space.level).abs() < 0.5,
                "{}: {all} dB",
                ROOMS[index]
            );
        }
    }

    #[test]
    fn a_closed_room_rings_out_and_stops() {
        let mut room = Room::new(0, FS);
        let block = |room: &mut Room, x: f32| {
            let (input, mut l, mut r) = ([x; 128], [0f32; 128], [0f32; 128]);
            room.process_add([&input, &input], 1.0, [&mut l, &mut r]);
            l.iter().chain(&r).fold(0f32, |m, x| m.max(x.abs()))
        };
        assert_eq!(block(&mut room, 1.0), 0.0, "closed at first");
        room.open(true);
        let mut peak = 0f32;
        for i in 0..100 {
            peak = peak.max(block(&mut room, if i % 2 == 0 { 30.0 } else { -30.0 }));
        }
        assert!(peak > 0.1);
        room.open(false);
        assert!(block(&mut room, 0.0) > 0.0, "still rings");
        for _ in 0..(3.0 * FS) as usize / 128 {
            block(&mut room, 0.0);
        }
        assert!(!room.sounding);
        assert_eq!(block(&mut room, 0.0), 0.0);
    }

    #[test]
    fn a_short_sound_is_not_lost_in_the_gap() {
        for index in 0..ROOMS.len() {
            let whole = response(index, 1.0);
            let mut room = Room::new(index, FS);
            (room.open, room.target) = (1.0, 1.0);
            let (mut input, mut out) = ([0f32; 128], Vec::new());
            input[0] = 1.0;
            for _ in 0..whole.len() / 128 {
                let (mut l, mut r) = ([0f32; 128], [0f32; 128]);
                room.process_add([&input, &input], 1.0, [&mut l, &mut r]);
                input[0] = 0.0;
                out.extend(l.into_iter().zip(r));
            }
            for (a, (l, r)) in whole.iter().zip(out) {
                // It may stop when silent.
                assert!((a[0] - l).abs() < 1e-3 && (a[1] - r).abs() < 1e-3);
            }
        }
    }
}
