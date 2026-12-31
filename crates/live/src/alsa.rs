//! Sound output and MIDI input on Linux, through the system's ALSA library.
//!
//! Another system needs its own version of this file with the same public items.
use crate::message::Message;
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CStr, CString};
use std::ptr::null_mut;

#[link(name = "asound")]
extern "C" {
    fn snd_strerror(error: c_int) -> *const c_char;
    fn snd_pcm_open(
        pcm: *mut *mut c_void,
        name: *const c_char,
        stream: c_int,
        mode: c_int,
    ) -> c_int;
    fn snd_pcm_set_params(
        pcm: *mut c_void,
        format: c_int,
        access: c_int,
        channels: c_uint,
        rate: c_uint,
        soft_resample: c_int,
        latency_us: c_uint,
    ) -> c_int;
    fn snd_pcm_get_params(pcm: *mut c_void, buffer: *mut c_ulong, period: *mut c_ulong) -> c_int;
    fn snd_pcm_writei(pcm: *mut c_void, frames: *const c_void, count: c_ulong) -> c_long;
    fn snd_pcm_recover(pcm: *mut c_void, error: c_int, silent: c_int) -> c_int;
    fn snd_pcm_delay(pcm: *mut c_void, frames: *mut c_long) -> c_int;
    fn snd_pcm_close(pcm: *mut c_void) -> c_int;

    fn snd_seq_open(
        seq: *mut *mut c_void,
        name: *const c_char,
        streams: c_int,
        mode: c_int,
    ) -> c_int;
    fn snd_seq_close(seq: *mut c_void) -> c_int;
    fn snd_seq_set_client_name(seq: *mut c_void, name: *const c_char) -> c_int;
    fn snd_seq_client_id(seq: *mut c_void) -> c_int;
    fn snd_seq_create_simple_port(
        seq: *mut c_void,
        name: *const c_char,
        capabilities: c_uint,
        kind: c_uint,
    ) -> c_int;
    fn snd_seq_connect_from(seq: *mut c_void, port: c_int, client: c_int, from: c_int) -> c_int;
    fn snd_seq_event_input(seq: *mut c_void, event: *mut *mut Event) -> c_int;
    fn snd_seq_client_info_malloc(info: *mut *mut c_void) -> c_int;
    fn snd_seq_client_info_free(info: *mut c_void);
    fn snd_seq_client_info_set_client(info: *mut c_void, client: c_int);
    fn snd_seq_client_info_get_client(info: *const c_void) -> c_int;
    fn snd_seq_client_info_get_name(info: *const c_void) -> *const c_char;
    fn snd_seq_get_any_client_info(seq: *mut c_void, client: c_int, info: *mut c_void) -> c_int;
    fn snd_seq_query_next_client(seq: *mut c_void, info: *mut c_void) -> c_int;
    fn snd_seq_port_info_malloc(info: *mut *mut c_void) -> c_int;
    fn snd_seq_port_info_free(info: *mut c_void);
    fn snd_seq_port_info_set_client(info: *mut c_void, client: c_int);
    fn snd_seq_port_info_set_port(info: *mut c_void, port: c_int);
    fn snd_seq_port_info_get_port(info: *const c_void) -> c_int;
    fn snd_seq_port_info_get_capability(info: *const c_void) -> c_uint;
    fn snd_seq_get_any_port_info(
        seq: *mut c_void,
        client: c_int,
        port: c_int,
        info: *mut c_void,
    ) -> c_int;
    fn snd_seq_query_next_port(seq: *mut c_void, info: *mut c_void) -> c_int;

    fn sched_setscheduler(pid: c_int, policy: c_int, priority: *const c_int) -> c_int;
}

/// `snd_seq_event_t`. The payload is a union; its fields are read by offset.
#[repr(C, align(4))]
struct Event {
    kind: u8,
    flags: u8,
    tag: u8,
    queue: u8,
    time: [u8; 8],
    source: [u8; 2],
    target: [u8; 2],
    data: [u8; 12],
}

const NOTE_ON: u8 = 6;
const NOTE_OFF: u8 = 7;
const CONTROLLER: u8 = 10;
const PORT_START: u8 = 63;
const PORT_EXIT: u8 = 64;
const SUSTAIN: u32 = 64;
const ALL_NOTES_OFF: u32 = 123;
/// Capabilities to read from a port and to subscribe to that.
const READABLE: c_uint = 1 | 1 << 5;
const WRITABLE: c_uint = 1 << 1 | 1 << 6;
const APPLICATION: c_uint = 1 << 20;
/// Client and port that announce new devices.
const ANNOUNCE: (c_int, c_int) = (0, 1);
/// Client that only passes on what other programs send to it.
const MIDI_THROUGH: c_int = 14;

fn check(result: c_int, what: &str) -> Result<c_int, String> {
    if result < 0 {
        // SAFETY: the library returns a static string for any number.
        let reason = unsafe { CStr::from_ptr(snd_strerror(result)) };
        return Err(format!("{what}: {}", reason.to_string_lossy()));
    }
    Ok(result)
}

/// Plays blocks of interleaved stereo samples.
pub struct Output(*mut c_void);

// SAFETY: the handle may be used from any one thread at a time.
unsafe impl Send for Output {}

impl Output {
    /// Opens `device` with a buffer of about `latency` in seconds.
    pub fn open(device: &str, rate: u32, latency: f64) -> Result<Self, String> {
        const PLAYBACK: c_int = 0;
        const FLOAT_LE: c_int = 14;
        const INTERLEAVED: c_int = 3;
        let name = CString::new(device).map_err(|e| e.to_string())?;
        let latency = (1e6 * latency) as c_uint;
        let mut pcm = null_mut();
        // SAFETY: `pcm` and `name` live through the call, which sets `pcm` if it succeeds.
        let opened = unsafe { snd_pcm_open(&mut pcm, name.as_ptr(), PLAYBACK, 0) };
        check(opened, &format!("cannot open the sound device {device}"))?;
        let output = Self(pcm);
        // SAFETY: `pcm` is open.
        let set = unsafe { snd_pcm_set_params(pcm, FLOAT_LE, INTERLEAVED, 2, rate, 1, latency) };
        check(set, "cannot set up the sound device")?;
        Ok(output)
    }

    /// Frames in the buffer and in a period.
    pub fn sizes(&self) -> (u64, u64) {
        let (mut buffer, mut period) = (0, 0);
        // SAFETY: the handle is open and both numbers live through the call.
        unsafe { snd_pcm_get_params(self.0, &mut buffer, &mut period) };
        (buffer, period)
    }

    /// Frames written that have not been heard yet, as far as the sound system knows.
    pub fn delay(&self) -> Option<u32> {
        let mut frames = 0;
        // SAFETY: the handle is open and `frames` lives through the call.
        let result = unsafe { snd_pcm_delay(self.0, &mut frames) };
        (result >= 0).then(|| frames.max(0) as u32)
    }

    /// Waits until there is room for all `samples`. Returns true if the sound had dropped out.
    pub fn write(&mut self, mut samples: &[f32]) -> Result<bool, String> {
        let mut dropped = false;
        while !samples.is_empty() {
            let frames = samples.len() as c_ulong / 2;
            // SAFETY: `samples` holds that many frames of two floats.
            let written = unsafe { snd_pcm_writei(self.0, samples.as_ptr().cast(), frames) };
            if written < 0 {
                // SAFETY: the handle is open.
                let recovered = unsafe { snd_pcm_recover(self.0, written as c_int, 1) };
                check(recovered, "the sound device failed")?;
                dropped = true;
            } else {
                samples = &samples[2 * written as usize..];
            }
        }
        Ok(dropped)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        // SAFETY: the handle is open and not used again.
        unsafe { snd_pcm_close(self.0) };
    }
}

/// Lets the calling thread run before all ordinary ones. Returns false if the system refuses.
pub fn raise_priority() -> bool {
    const FIFO: c_int = 1;
    // SAFETY: a `sched_param` holds a single int.
    unsafe { sched_setscheduler(0, FIFO, &10) == 0 }
}

/// Receives from all MIDI devices, also those connected later.
pub struct Input {
    seq: *mut c_void,
    port: c_int,
}

impl Input {
    pub fn open() -> Result<Self, String> {
        const INPUT: c_int = 2;
        let mut seq = null_mut();
        // SAFETY: `seq` lives through the call, which sets it if it succeeds.
        let opened = unsafe { snd_seq_open(&mut seq, c"default".as_ptr(), INPUT, 0) };
        check(opened, "cannot open MIDI")?;
        let mut input = Self { seq, port: 0 };
        // SAFETY: `seq` is open.
        unsafe { snd_seq_set_client_name(seq, c"Piano".as_ptr()) };
        // SAFETY: `seq` is open.
        let port =
            unsafe { snd_seq_create_simple_port(seq, c"in".as_ptr(), WRITABLE, APPLICATION) };
        input.port = check(port, "cannot create a MIDI port")?;
        let (client, port) = ANNOUNCE;
        // SAFETY: `seq` is open.
        let connected = unsafe { snd_seq_connect_from(seq, input.port, client, port) };
        check(connected, "cannot watch for MIDI devices")?;
        Ok(input)
    }

    /// Connects to all devices there are, and returns their names.
    pub fn connect_all(&mut self) -> Vec<String> {
        let mut names = Vec::new();
        let (mut client, mut port) = (null_mut(), null_mut());
        // SAFETY: both infos are allocated before use and freed at the end, and `seq` is open.
        unsafe {
            if snd_seq_client_info_malloc(&mut client) < 0 {
                return names;
            }
            if snd_seq_port_info_malloc(&mut port) < 0 {
                snd_seq_client_info_free(client);
                return names;
            }
            snd_seq_client_info_set_client(client, -1);
            while snd_seq_query_next_client(self.seq, client) >= 0 {
                let id = snd_seq_client_info_get_client(client);
                snd_seq_port_info_set_client(port, id);
                snd_seq_port_info_set_port(port, -1);
                while snd_seq_query_next_port(self.seq, port) >= 0 {
                    names.extend(self.connect(id, snd_seq_port_info_get_port(port)));
                }
            }
            snd_seq_port_info_free(port);
            snd_seq_client_info_free(client);
        }
        names
    }

    /// Connects to a port if it is a device or program that sends, and returns its name.
    fn connect(&mut self, client: c_int, port: c_int) -> Option<String> {
        // SAFETY: `seq` is open, and both infos are allocated before use and freed at the end.
        unsafe {
            if [ANNOUNCE.0, MIDI_THROUGH, snd_seq_client_id(self.seq)].contains(&client) {
                return None;
            }
            let (mut client_info, mut port_info) = (null_mut(), null_mut());
            if snd_seq_client_info_malloc(&mut client_info) < 0 {
                return None;
            }
            if snd_seq_port_info_malloc(&mut port_info) < 0 {
                snd_seq_client_info_free(client_info);
                return None;
            }
            let found = snd_seq_get_any_client_info(self.seq, client, client_info) >= 0
                && snd_seq_get_any_port_info(self.seq, client, port, port_info) >= 0
                && snd_seq_port_info_get_capability(port_info) & READABLE == READABLE
                && snd_seq_connect_from(self.seq, self.port, client, port) >= 0;
            let name = found.then(|| {
                CStr::from_ptr(snd_seq_client_info_get_name(client_info))
                    .to_string_lossy()
                    .into_owned()
            });
            snd_seq_port_info_free(port_info);
            snd_seq_client_info_free(client_info);
            name
        }
    }

    /// Waits for the next events and passes on what they mean. `connected` is told the name of a
    /// device that has just been connected.
    pub fn receive(
        &mut self,
        mut send: impl FnMut(Message),
        connected: impl Fn(&str),
    ) -> Result<(), String> {
        const OVERRUN: c_int = -28;
        let mut event = null_mut();
        // SAFETY: `seq` is open. If the call succeeds, the event stays valid until the next one.
        let result = unsafe { snd_seq_event_input(self.seq, &mut event) };
        if result == OVERRUN {
            // Events were lost, among them perhaps the release of a key.
            release_all(&mut send);
            return Ok(());
        }
        check(result, "MIDI failed")?;
        // SAFETY: see above.
        let Some(&Event { kind, data, .. }) = (unsafe { event.as_ref() }) else {
            return Ok(());
        };
        let number = |at: usize| u32::from_ne_bytes([0, 1, 2, 3].map(|i| data[at + i]));
        match kind {
            NOTE_ON if data[2] > 0 => send(Message::On(data[1], data[2].min(127))),
            NOTE_ON | NOTE_OFF => send(Message::Off(data[1])),
            CONTROLLER if number(4) == SUSTAIN => send(Message::Pedal(number(8).min(127) as u8)),
            CONTROLLER if number(4) == ALL_NOTES_OFF => release_all(&mut send),
            PORT_START => {
                if let Some(name) = self.connect(data[0].into(), data[1].into()) {
                    connected(&name);
                }
            }
            // The device may have gone with keys held.
            PORT_EXIT => release_all(&mut send),
            _ => {}
        }
        Ok(())
    }
}

fn release_all(send: &mut impl FnMut(Message)) {
    (0..128).for_each(|key| send(Message::Off(key)));
    send(Message::Pedal(0));
}

impl Drop for Input {
    fn drop(&mut self) {
        // SAFETY: the handle is open and not used again.
        unsafe { snd_seq_close(self.seq) };
    }
}

// SAFETY: the handle may be used from any one thread at a time.
unsafe impl Send for Input {}
