use crate::{Complex, NoteParams};
use std::f64::consts::TAU;

/// One way in which the strings of a note move together, for one partial.
#[derive(Clone, Copy, Debug)]
pub struct UnisonMode {
    /// Growth (negative) and frequency offset from the partial, in rad/s.
    pub rate: Complex,
    /// Share in the force on the bridge when all strings are struck alike.
    pub weight: Complex,
}

/// Modes of partial `n` of all strings of a note: those of [`coupled_modes`], then the motion
/// parallel to the soundboard, if any.
pub fn unison_modes(p: &NoteParams, n: f64) -> Vec<UnisonMode> {
    let mut modes = coupled_modes(p, n);
    if p.sideways > 0.0 {
        let offset = TAU * p.partial(n) * (p.sideways_ratio() - 1.0);
        modes.push(UnisonMode {
            rate: Complex::new(-p.decay(p.partial(n)), offset),
            weight: Complex::new(p.sideways, 0.0),
        });
    }
    modes
}

/// Modes of the strings' motion towards the soundboard, coupled by a bridge that gives way. Their
/// weights sum to the string count.
///
/// With `a_i` the partial's amplitude on string `i`, which is detuned by `d_i`, the bridge takes
/// `a_i' = (j d_i - loss) a_i - g * sum(a)`. The answer of `sum(a)` to equal strikes is
/// `S / (1 + g S)` with `S = sum(1 / (s - j d_i + loss))`; its poles and residues are the modes.
/// Moving together, the strings lose energy fast; moving against each other, slowly.
pub(crate) fn coupled_modes(p: &NoteParams, n: f64) -> Vec<UnisonMode> {
    let loss = p.decay(p.partial(n));
    let g = p.bridge_rate(n);
    let count = usize::from(p.strings);
    if count == 1 {
        return vec![UnisonMode {
            rate: Complex::new(-loss - g, 0.0),
            weight: Complex::new(1.0, 0.0),
        }];
    }
    assert!(g > 0.0, "several strings need a bridge that couples them");
    let single: Vec<Complex> = (0..count)
        .map(|i| Complex::new(0.0, TAU * p.partial(n) * (p.detune_ratio(i, n) - 1.0)))
        .collect();
    // Durand-Kerner on prod(s - s_i) + g * sum_i(prod_{k != i}(s - s_k)), all roots at once.
    let value = |s: Complex| {
        let skip = |i: usize| {
            (0..count)
                .filter(|&k| k != i)
                .fold(Complex::new(1.0, 0.0), |m, k| m * (s - single[k]))
        };
        let rest = (0..count).fold(Complex::default(), |sum, i| sum + skip(i));
        skip(count) + rest * Complex::new(g, 0.0)
    };
    let size = g * count as f64 + single.iter().fold(0f64, |m, s| m.max(s.abs()));
    let mut roots: Vec<Complex> = (0..count)
        .map(|i| Complex::polar(size, 0.4 + TAU * i as f64 / count as f64))
        .collect();
    for _ in 0..200 {
        let mut moved = 0f64;
        for i in 0..count {
            let others = (0..count)
                .filter(|&k| k != i)
                .fold(Complex::new(1.0, 0.0), |m, k| m * (roots[i] - roots[k]));
            let step = value(roots[i]) / others;
            roots[i] = roots[i] - step;
            moved = moved.max(step.abs());
        }
        if moved < 1e-13 * size {
            break;
        }
    }
    roots
        .iter()
        .map(|&s| {
            let slope = single.iter().fold(Complex::default(), |sum, &i| {
                let d = s - i;
                sum + Complex::new(1.0, 0.0) / (d * d)
            });
            UnisonMode {
                rate: Complex::new(s.re - loss, s.im),
                weight: Complex::new(1.0, 0.0) / (slope * Complex::new(g * g, 0.0)),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FIRST_KEY, LAST_KEY};

    /// The modes against a step-by-step solution of the coupled strings.
    #[test]
    fn modes_match_the_coupled_equations_on_all_keys() {
        for key in FIRST_KEY..=LAST_KEY {
            let p = NoteParams::for_key(key);
            let count = usize::from(p.strings);
            for n in [1.0, 4.0] {
                let modes = coupled_modes(&p, n);
                let total = modes.iter().fold(Complex::default(), |s, m| s + m.weight);
                assert!((total - Complex::new(count as f64, 0.0)).abs() < 1e-8);
                assert!(modes.iter().all(|m| m.rate.re < 0.0), "key {key}");

                let (g, loss) = (p.bridge_rate(n), p.decay(p.partial(n)));
                let own: Vec<Complex> = (0..count)
                    .map(|i| Complex::new(-loss, TAU * p.partial(n) * (p.detune_ratio(i, n) - 1.0)))
                    .collect();
                let slope = |a: &[Complex]| -> Vec<Complex> {
                    let sum = a.iter().fold(Complex::default(), |s, &a| s + a);
                    a.iter()
                        .zip(&own)
                        .map(|(&a, &o)| a * o - sum * Complex::new(g, 0.0))
                        .collect()
                };
                let add = |a: &[Complex], b: &[Complex], h: f64| -> Vec<Complex> {
                    a.iter()
                        .zip(b)
                        .map(|(&a, &b)| a + b * Complex::new(h, 0.0))
                        .collect()
                };
                let end = 2.0 / loss;
                let steps = 4000;
                let h = end / f64::from(steps);
                let mut a = vec![Complex::new(1.0, 0.0); count];
                for _ in 0..steps {
                    let k1 = slope(&a);
                    let k2 = slope(&add(&a, &k1, h / 2.0));
                    let k3 = slope(&add(&a, &k2, h / 2.0));
                    let k4 = slope(&add(&a, &k3, h));
                    for (k, w) in [(k1, 1.0), (k2, 2.0), (k3, 2.0), (k4, 1.0)] {
                        a = add(&a, &k, w * h / 6.0);
                    }
                }
                let stepped = a.iter().fold(Complex::default(), |s, &a| s + a);
                let exact = modes.iter().fold(Complex::default(), |s, m| {
                    s + m.weight * Complex::polar((m.rate.re * end).exp(), m.rate.im * end)
                });
                assert!((stepped - exact).abs() < 1e-6, "key {key} partial {n}");
            }
        }
    }
}
