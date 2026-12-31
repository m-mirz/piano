use engine_commuted::design::LoopDesign;
use piano_core::{NoteParams, FIRST_KEY, LAST_KEY};
use std::f64::consts::{PI, TAU};

const FS: f64 = 48_000.0;

/// Checks the loop's resonances against the parameter table on every key.
#[test]
fn tuning_decay_and_stability() {
    let mut bad = Vec::new();
    for key in FIRST_KEY..=LAST_KEY {
        let p = NoteParams::for_key(key);
        let d = LoopDesign::new(&p, FS);
        let (mut first, mut cents, mut decay) = (0.0, 0f64, 0f64);
        let mut worst = (0, 0);
        for n in 1..=d.designed_partials {
            let f = p.partial(n as f64);
            let (w, rate) = d.resonance(n, TAU * f / FS);
            let c = 1200.0 * (w * FS / TAU / f).log2();
            if n == 1 {
                first = c;
            }
            if c.abs() > cents {
                (cents, worst.0) = (c.abs(), n);
            }
            let e = (rate * FS / p.decay(f) - 1.0).abs();
            if e > decay {
                (decay, worst.1) = (e, n);
            }
        }
        let peak = (0..=4000)
            .map(|i| d.loss_gain(PI * i as f64 / 4000.0).abs())
            .fold(0.0, f64::max);
        println!(
            "key {key:3} partials {:3} sections {:2} delay {:4}  f1 {first:+.3} c  worst {cents:.3} c (n={})  decay {:.1}% (n={})  peak gain {peak:.6}",
            d.designed_partials, d.sections.len(), d.delay, worst.0, decay * 100.0, worst.1
        );
        if !(first.abs() < 1.0 && cents < 3.0 && decay < 0.10 && peak < 1.0) {
            bad.push(key);
        }
    }
    assert!(bad.is_empty(), "keys out of tolerance: {bad:?}");
}
