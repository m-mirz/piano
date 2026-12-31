use crate::params::interp_log;

/// Felt hammer, as it acts on one string of the note.
#[derive(Clone, Copy, Debug)]
pub struct HammerParams {
    /// Share of the hammer's mass that one string carries, in kg.
    pub mass: f64,
    /// Felt law `F = stiffness * (u + relaxation * du/dt)` with
    /// `u = x^exponent * (1 + (x / hardening)^3)`, `x` the compression in metres and `F` in
    /// newtons. Felt does not pull, so `F` is never negative.
    pub stiffness: f64,
    pub exponent: f64,
    /// Compression in metres from which the felt gets hard much faster. Without it, hard strikes
    /// would lack the highest partials.
    pub hardening: f64,
    /// Makes the felt push harder while it is compressed than while it recovers, in seconds.
    pub relaxation: f64,
}

/// Hammer speed at the string in m/s for a `velocity` of 0..=1.
pub fn hammer_speed(velocity: f64) -> f64 {
    // Fitted to layers 1, 4, 8, 12 and 16 of the Salamander Grand by analysis/tone.py.
    const SPEEDS: [(f64, f64); 6] = [
        (0.0, 0.41),
        (0.0625, 0.46),
        (0.25, 1.02),
        (0.5, 1.53),
        (0.75, 2.21),
        (1.0, 3.83),
    ];
    interp_log(velocity.clamp(0.0, 1.0), &SPEEDS)
}

/// A hammer in flight or in contact. Positions are measured like the string's displacement.
#[derive(Clone, Copy, Debug)]
pub struct Hammer {
    params: HammerParams,
    position: f64,
    speed: f64,
    /// `u` at the last step.
    last: f64,
    /// Time since the felt last touched the string, in seconds.
    separated: f64,
}

impl Hammer {
    /// Starts with the felt just touching a string displaced by `string`.
    pub fn new(params: HammerParams, speed: f64, string: f64) -> Self {
        Self {
            params,
            position: string,
            speed,
            last: 0.0,
            separated: 0.0,
        }
    }

    /// Returns the force on a string displaced by `string`, and moves the hammer on by `dt`.
    pub fn step(&mut self, string: f64, dt: f64) -> f64 {
        let compression = self.position - string;
        let u = if compression > 0.0 {
            self.separated = 0.0;
            // Single precision is several times faster, and exact enough for felt.
            let power: f64 = (compression as f32)
                .powf(self.params.exponent as f32)
                .into();
            power * (1.0 + (compression / self.params.hardening).powi(3))
        } else {
            self.separated += dt;
            0.0
        };
        let rate = (u - self.last) / dt;
        self.last = u;
        let force = (self.params.stiffness * (u + self.params.relaxation * rate)).max(0.0);
        self.speed -= force / self.params.mass * dt;
        self.position += self.speed * dt;
        force
    }

    pub fn separated(&self) -> f64 {
        self.separated
    }

    /// Kinetic energy in joules.
    pub fn energy(&self) -> f64 {
        0.5 * self.params.mass * self.speed * self.speed
    }
}
