use crate::NoteParams;

/// Fixed force that does not depend on the string, to measure the string alone.
/// A squared half-sine: smooth at both ends, evaluable at any time.
#[derive(Clone, Copy, Debug)]
pub struct ForcePulse {
    /// Peak force in newtons.
    pub peak: f64,
    /// Duration in seconds.
    pub duration: f64,
}

impl ForcePulse {
    /// Velocity changes loudness only, unlike with a hammer.
    pub fn new(p: &NoteParams, velocity: f64) -> Self {
        Self {
            peak: 20.0 * velocity,
            duration: p.contact,
        }
    }

    pub fn at(&self, t: f64) -> f64 {
        if t <= 0.0 || t >= self.duration {
            return 0.0;
        }
        self.peak * (std::f64::consts::PI * t / self.duration).sin().powi(2)
    }
}
