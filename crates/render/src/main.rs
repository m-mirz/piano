//! Renders one note to a WAV file: `render <modal|commuted> <key> <velocity> <seconds> <out.wav> [bridge | string | contact-ms]`
//! `bridge` leaves out the soundboard, so the output is the force on the bridge.
//! `string` leaves one string on a rigid bridge without a soundboard, to measure it alone. With a contact time, a fixed
//! force pulse also replaces the hammer. A short one excites all partials, which the analysis needs.
//! `render params` prints the shared note parameters as CSV, for the analysis scripts.
mod wav;

use engine_commuted::CommutedEngine;
use engine_modal::ModalEngine;
use piano_core::{Engine, NoteParams, Soundboard, FIRST_KEY, LAST_KEY};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

const FS: u32 = 48_000;
const BLOCK: usize = 128;
/// Bridge force in newtons to full scale. Fixed, so engines stay comparable.
const OUTPUT_GAIN: f32 = 1.0 / 60.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["params"] {
        println!("key,f0,b,loss_const,loss_quad,strike");
        for key in FIRST_KEY..=LAST_KEY {
            let p = NoteParams::for_key(key);
            println!(
                "{key},{},{},{},{},{}",
                p.f0, p.b, p.loss_const, p.loss_quad, p.strike
            );
        }
        return Ok(());
    }
    let [name, key, velocity, seconds, path, contact @ ..] = args.as_slice() else {
        return Err(
            "usage: render <modal|commuted> <key> <velocity 0-1> <seconds> <out.wav> [bridge | string | contact-ms]"
                .into(),
        );
    };
    let key: u8 = key.parse()?;
    if !(FIRST_KEY..=LAST_KEY).contains(&key) {
        return Err(format!("key must be {FIRST_KEY}-{LAST_KEY}").into());
    }
    let seconds: f64 = seconds.parse()?;
    let mode = contact.first().map(String::as_str);
    let single = !matches!(mode, None | Some("bridge"));
    let contact: Option<f64> = match mode {
        None | Some("bridge" | "string") => None,
        Some(ms) => Some(ms.parse()?),
    };
    let params = |key| {
        let mut p = NoteParams::for_key(key);
        if single {
            p = p.single_string();
        }
        if let Some(ms) = contact {
            p.contact = ms * 1e-3;
            p.fixed_pulse = true;
        }
        p
    };
    let response = mode.is_none().then(|| Soundboard::synthetic(FS.into()));
    let soundboard = response.as_ref();
    let mut engine: Box<dyn Engine> = match name.as_str() {
        "modal" => Box::new(ModalEngine::with_params(
            FS.into(),
            key..=key,
            params,
            soundboard,
        )),
        "commuted" => Box::new(CommutedEngine::with_params(
            FS.into(),
            key..=key,
            params,
            soundboard,
        )),
        _ => return Err(format!("unknown engine {name}").into()),
    };
    let (mut l, mut r) = ([0f32; BLOCK], [0f32; BLOCK]);
    let mut peak = 0f32;
    let mut busy = 0.0;
    engine.note_on(key, velocity.parse()?);
    let blocks = (seconds * f64::from(FS) / BLOCK as f64).ceil() as usize;
    let mut out = BufWriter::new(File::create(path)?);
    wav::write_header(&mut out, FS, blocks.saturating_mul(BLOCK))?;
    for _ in 0..blocks {
        let start = Instant::now();
        engine.process(&mut l, &mut r);
        busy += start.elapsed().as_secs_f64();
        for (a, b) in l.iter().zip(&r) {
            peak = peak.max((a * OUTPUT_GAIN).abs());
            wav::write_frame(&mut out, a * OUTPUT_GAIN, b * OUTPUT_GAIN)?;
        }
    }
    out.flush()?;
    println!(
        "{path}: peak {peak:.3}, {:.3}% of real time",
        100.0 * busy / seconds
    );
    Ok(())
}
