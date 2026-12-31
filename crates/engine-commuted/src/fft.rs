//! Small complex FFT for design time.
use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};

#[derive(Clone, Copy, Debug, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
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

/// Forward transform in place, without scaling. The length must be a power of two.
pub fn fft(x: &mut [Complex]) {
    let n = x.len();
    assert!(n.is_power_of_two());
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits).min(usize::BITS - 1);
        if i < j {
            x.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let twiddles: Vec<Complex> = (0..half)
            .map(|k| Complex::polar(1.0, -TAU * k as f64 / (2 * half) as f64))
            .collect();
        for block in x.chunks_mut(2 * half) {
            let (a, b) = block.split_at_mut(half);
            for ((a, b), &w) in a.iter_mut().zip(b).zip(&twiddles) {
                let t = *b * w;
                (*a, *b) = (*a + t, *a - t);
            }
        }
        half *= 2;
    }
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
