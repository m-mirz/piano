use crate::BLOCK;

/// Loudest sample that leaves the limiter.
const CEILING: f32 = 0.95;
/// Share of the way back to full level per block: some 0.3 s.
const RECOVERY: f32 = BLOCK as f32 / 12_800.0;

/// Turns loud passages down smoothly instead of cutting off their peaks. Looks one block ahead, so
/// it delays the sound by as much.
pub struct Limiter {
    /// The block to play next, and the gain that it needs.
    held: [f32; 2 * BLOCK],
    need: f32,
    gain: f32,
}

impl Limiter {
    pub fn new() -> Self {
        Self {
            held: [0.0; 2 * BLOCK],
            need: 1.0,
            gain: 1.0,
        }
    }

    /// Swaps a block of interleaved samples for the one before. Returns true if that was turned down.
    pub fn process(&mut self, block: &mut [f32; 2 * BLOCK]) -> bool {
        let peak = block.iter().fold(0f32, |m, x| m.max(x.abs()));
        let next = if peak > CEILING { CEILING / peak } else { 1.0 };
        // The gain at both ends of a block is low enough for all of it.
        let recovered = self.gain + RECOVERY * (1.0 - self.gain);
        let end = recovered.min(self.need).min(next);
        std::mem::swap(block, &mut self.held);
        for (i, frame) in block.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let gain = self.gain + (end - self.gain) * (i + 1) as f32 / BLOCK as f32;
            frame.iter_mut().for_each(|x| *x *= gain);
        }
        self.need = next;
        self.gain = end;
        end < 0.99
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stays_below_the_ceiling_and_leaves_quiet_sound_alone() {
        let mut limiter = Limiter::new();
        let sound = |i: usize| {
            let level = if (10_000..30_000).contains(&i) {
                4.0
            } else {
                0.5
            };
            level * (i as f32 * 0.05).sin()
        };
        let mut last = [0.0; 2 * BLOCK];
        for b in 0..40_000 / BLOCK {
            let block = std::array::from_fn(|i| sound(2 * BLOCK * b + i));
            let mut out = block;
            limiter.process(&mut out);
            assert!(out.iter().all(|x| x.abs() <= CEILING + 1e-6));
            if BLOCK * b < 4_000 {
                assert_eq!(out, last);
            }
            last = block;
        }
    }
}
