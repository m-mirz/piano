//! Complex numbers and a small FFT.
use std::f64::consts::TAU;
use std::ops::{Add, Div, Mul, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    pub fn polar(r: f64, angle: f64) -> Self {
        Self {
            re: r * angle.cos(),
            im: r * angle.sin(),
        }
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

impl Div for Complex {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let square = o.re * o.re + o.im * o.im;
        Self {
            re: (self.re * o.re + self.im * o.im) / square,
            im: (self.im * o.re - self.re * o.im) / square,
        }
    }
}

/// Fourier transform of a fixed length, which must be a power of two. Running it allocates nothing.
pub struct Fft {
    twiddles: Vec<Complex>,
    length: usize,
}

impl Fft {
    pub fn new(length: usize) -> Self {
        assert!(length.is_power_of_two());
        let twiddles = (0..length / 2)
            .map(|k| Complex::polar(1.0, -TAU * k as f64 / length as f64))
            .collect();
        Self { twiddles, length }
    }

    /// Forward transform in place, without scaling.
    pub fn run(&self, x: &mut [Complex]) {
        let n = self.length;
        assert_eq!(x.len(), n);
        let bits = n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - bits).min(usize::BITS - 1);
            if i < j {
                x.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let twiddles = self.twiddles.iter().step_by(n / (2 * half));
            for block in x.chunks_mut(2 * half) {
                let (a, b) = block.split_at_mut(half);
                for ((a, b), &w) in a.iter_mut().zip(b).zip(twiddles.clone()) {
                    let t = *b * w;
                    (*a, *b) = (*a + t, *a - t);
                }
            }
            half *= 2;
        }
    }
}

/// Forward transform in place, without scaling. The length must be a power of two.
pub fn fft(x: &mut [Complex]) {
    Fft::new(x.len()).run(x);
}

/// Convolution of two whole signals.
pub fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let length = a.len() + b.len() - 1;
    let plan = Fft::new(length.next_power_of_two().max(2));
    let spectrum = |signal: &[f64]| {
        let mut x = vec![Complex::default(); plan.length];
        for (x, &s) in x.iter_mut().zip(signal) {
            x.re = s;
        }
        plan.run(&mut x);
        x
    };
    let half = plan.length / 2;
    let product: Vec<Complex> = spectrum(a)
        .iter()
        .zip(&spectrum(b))
        .take(half + 1)
        .map(|(&a, &b)| a * b)
        .collect();
    let mut out = inverse_real(&product);
    out.truncate(length);
    out
}

/// Real signal of `2 * (spectrum.len() - 1)` samples from bins 0 up to half the sample rate.
pub fn inverse_real(spectrum: &[Complex]) -> Vec<f64> {
    let n = 2 * (spectrum.len() - 1);
    // The forward transform of the conjugate is the conjugate of the inverse.
    let mut x: Vec<Complex> = (0..n)
        .map(|k| {
            if k <= n / 2 {
                Complex {
                    im: -spectrum[k].im,
                    ..spectrum[k]
                }
            } else {
                spectrum[n - k]
            }
        })
        .collect();
    fft(&mut x);
    x.iter().map(|c| c.re / n as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_inverts() {
        let x: Vec<f64> = (0..16).map(|i| f64::from(i * i % 7)).collect();
        let mut c: Vec<Complex> = x.iter().map(|&re| Complex { re, im: 0.0 }).collect();
        fft(&mut c);
        for (a, b) in x.iter().zip(inverse_real(&c[..=8])) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
