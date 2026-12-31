//! Minimal WAV writer: stereo, 32-bit float.
use std::io::{self, Write};

const FRAME_BYTES: u32 = 8;
/// Header bytes counted by the RIFF size field, which excludes its own first 8 bytes.
const RIFF_OVERHEAD: u32 = 50;

/// Writes the header for exactly `frames` stereo frames, which the caller must then write.
pub fn write_header(out: &mut impl Write, sample_rate: u32, frames: usize) -> io::Result<()> {
    let too_long = || io::Error::new(io::ErrorKind::InvalidInput, "too long for a WAV file");
    let frames = u32::try_from(frames).map_err(|_| too_long())?;
    let data_size = frames.checked_mul(FRAME_BYTES).ok_or_else(too_long)?;
    let riff_size = data_size.checked_add(RIFF_OVERHEAD).ok_or_else(too_long)?;

    out.write_all(b"RIFF")?;
    out.write_all(&riff_size.to_le_bytes())?;
    out.write_all(b"WAVEfmt ")?;
    out.write_all(&18u32.to_le_bytes())?;
    out.write_all(&3u16.to_le_bytes())?; // IEEE float
    out.write_all(&2u16.to_le_bytes())?; // channels
    out.write_all(&sample_rate.to_le_bytes())?;
    out.write_all(&(sample_rate * FRAME_BYTES).to_le_bytes())?;
    out.write_all(&(FRAME_BYTES as u16).to_le_bytes())?;
    out.write_all(&32u16.to_le_bytes())?; // bits per sample
    out.write_all(&0u16.to_le_bytes())?; // no format extension
    out.write_all(b"fact")?; // required for non-PCM formats
    out.write_all(&4u32.to_le_bytes())?;
    out.write_all(&frames.to_le_bytes())?;
    out.write_all(b"data")?;
    out.write_all(&data_size.to_le_bytes())
}

pub fn write_frame(out: &mut impl Write, left: f32, right: f32) -> io::Result<()> {
    out.write_all(&left.to_le_bytes())?;
    out.write_all(&right.to_le_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_the_bytes_written() {
        let mut out = Vec::new();
        write_header(&mut out, 48_000, 2).unwrap();
        let header = out.len();
        write_frame(&mut out, 0.5, -0.5).unwrap();
        write_frame(&mut out, 1.0, -1.0).unwrap();
        let size = |at: usize| u32::from_le_bytes(out[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(size(4), out.len() - 8);
        assert_eq!(size(header - 4), out.len() - header);
    }

    #[test]
    fn rejects_files_over_4_gib() {
        assert!(write_header(&mut Vec::new(), 48_000, 1 << 29).is_err());
    }
}
