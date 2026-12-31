use crate::{Complex, Fft};

const BLOCK: usize = 128;

/// Convolution with a long response, in real time and without delay.
///
/// The first `BLOCK` samples of the response act sample by sample. The rest is cut into parts of
/// the same length that act on whole blocks of past input, by FFT (overlap-save).
pub struct Convolver {
    head: Vec<f32>,
    /// Spectra of the later parts, `BLOCK + 1` bins each.
    parts: Vec<Vec<Complex>>,
    /// Spectra of past input blocks, a ring with the newest at `newest`.
    inputs: Vec<Vec<Complex>>,
    newest: usize,
    /// The previous block of input and the current one.
    input: Vec<f32>,
    /// What the later parts add to the current block.
    tail: Vec<f32>,
    position: usize,
    fft: Fft,
    work: Vec<Complex>,
}

impl Convolver {
    pub fn new(response: &[f64]) -> Self {
        let mut head: Vec<f32> = response.iter().take(BLOCK).map(|&x| x as f32).collect();
        head.resize(BLOCK, 0.0);
        let fft = Fft::new(2 * BLOCK);
        let parts: Vec<Vec<Complex>> = response
            .get(BLOCK..)
            .unwrap_or_default()
            .chunks(BLOCK)
            .map(|part| {
                let mut x = vec![Complex::default(); 2 * BLOCK];
                for (x, &h) in x.iter_mut().zip(part) {
                    x.re = h;
                }
                fft.run(&mut x);
                x.truncate(BLOCK + 1);
                x
            })
            .collect();
        Self {
            head,
            inputs: vec![vec![Complex::default(); BLOCK + 1]; parts.len()],
            parts,
            newest: 0,
            input: vec![0.0; 2 * BLOCK],
            tail: vec![0.0; BLOCK],
            position: 0,
            fft,
            work: vec![Complex::default(); 2 * BLOCK],
        }
    }

    /// Replaces `signal` by its convolution with the response.
    pub fn process(&mut self, signal: &mut [f32]) {
        for s in signal {
            let now = BLOCK + self.position;
            self.input[now] = *s;
            let recent = &self.input[now + 1 - BLOCK..=now];
            let direct: f32 = recent
                .iter()
                .rev()
                .zip(&self.head)
                .map(|(x, h)| x * h)
                .sum();
            *s = direct + self.tail[self.position];
            self.position += 1;
            if self.position == BLOCK {
                self.position = 0;
                self.finish_block();
            }
        }
    }

    fn finish_block(&mut self) {
        let count = self.parts.len();
        if count > 0 {
            for (w, &x) in self.work.iter_mut().zip(&self.input) {
                *w = Complex::new(x.into(), 0.0);
            }
            self.fft.run(&mut self.work);
            self.newest = (self.newest + count - 1) % count;
            self.inputs[self.newest].copy_from_slice(&self.work[..=BLOCK]);

            let sum = &mut self.work[..=BLOCK];
            sum.fill(Complex::default());
            let (late, early) = self.inputs.split_at(self.newest);
            for (part, input) in self.parts.iter().zip(early.iter().chain(late)) {
                for ((s, &p), &x) in sum.iter_mut().zip(part).zip(input) {
                    *s = *s + p * x;
                }
            }
            // The forward transform of the conjugate gives the inverse of a real signal.
            for k in 0..=BLOCK {
                let c = self.work[k];
                self.work[k].im = -c.im;
                if k > 0 && k < BLOCK {
                    self.work[2 * BLOCK - k] = c;
                }
            }
            self.fft.run(&mut self.work);
            for (t, w) in self.tail.iter_mut().zip(&self.work[BLOCK..]) {
                *t = (w.re / (2 * BLOCK) as f64) as f32;
            }
        }
        self.input.copy_within(BLOCK.., 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_direct_convolution_for_any_block_size() {
        let noise = |i: usize, k: u64| ((i as u64 * k + 7) * 7919 % 1009) as f64 / 1009.0 - 0.5;
        for length in [1, 100, 128, 129, 1000] {
            let response: Vec<f64> = (0..length).map(|i| noise(i, 31)).collect();
            let input: Vec<f32> = (0..3000).map(|i| noise(i, 17) as f32).collect();
            for block in [1, 128, 333] {
                let mut convolver = Convolver::new(&response);
                let mut out = input.clone();
                out.chunks_mut(block).for_each(|b| convolver.process(b));
                for (t, &o) in out.iter().enumerate() {
                    let direct: f64 = (0..=t.min(length - 1))
                        .map(|i| response[i] * f64::from(input[t - i]))
                        .sum();
                    assert!((direct - f64::from(o)).abs() < 1e-4, "{length} {block} {t}");
                }
            }
        }
    }
}
