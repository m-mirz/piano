use crate::NoteParams;

/// Fixed hammer force used until M2 replaces it with a simulated hammer.
/// A squared half-sine: smooth at both ends, evaluable at any time.
#[derive(Clone, Copy, Debug)]
pub struct ForcePulse {
    /// Peak force in newtons.
    pub peak: f64,
    /// Duration in seconds.
    pub duration: f64,
}

impl ForcePulse {
    /// Velocity changes loudness only; brightness follows in M2.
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
