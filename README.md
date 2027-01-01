# Piano

A grand piano computed from its physics instead of played from samples, by two engines that share
their parameters:

- **modal:** each partial of each string is a damped resonator, struck by a simulated felt hammer.
- **commuted:** each string is a delay loop, excited by a precomputed strike.

## Playing

The live program runs on Linux with ALSA or PipeWire, on x86 processors from about 2013 on. It needs
Rust and, on Debian and Ubuntu, `libasound2-dev`:

```
sudo apt install libasound2-dev
cargo run --release -p live
```

It starts with the modal engine and connects to all MIDI keyboards, also to those plugged in later.
Type and press Enter:

| Input | Effect |
|---|---|
| nothing | switch between the engines; the first time, building the other one takes some seconds |
| `+` or `-` | louder or softer by 2 dB |
| `r` | next room: chamber at the start, then hall, none and room |
| `r+` or `r-` | more or less of the room by 2 dB |
| `s` | show load, latency and the dropouts since the start |
| `q` | quit |

`cargo run --release -p live -- -20 40` starts at -20 dB with a buffer of 40 ms. The defaults are -10 dB
and 5 ms. A longer buffer helps against dropouts, which are likely without the priority described
below, but keys respond later. Try 8 or 11 ms if other programs keep the processor busy.

The name of an ALSA sound device may follow. `aplay -l` lists the sound cards: with `plughw:2,0`, the
program plays straight to device 0 of card 2, and the sound leaves the computer a few milliseconds
earlier. Other programs cannot use that card meanwhile.

### Latency

The program shows how long its sound takes to leave the computer, as far as the sound system knows. To
measure all of it, from the key to the ear, start the test mode, in which every key plays a short
sweep, and record it with a microphone next to the keyboard:

```
cargo run --release -p live -- test
.venv/bin/python analysis/latency.py
```

### Priority

If other programs keep the processor busy, the sound can come too late, which is heard as clicks or crackling and shown as `dropouts`. The program asks to run
before ordinary programs, but the system has to allow that. If it does not, the program says so when
it starts.

Where PipeWire is installed, the group `pipewire` usually has this right. Add yourself to it:

```
sudo usermod -aG pipewire $USER
```

Then log out and in again. `ulimit -r` should now print 95 instead of 0, and the message should be
gone. If the group has no such right, put this line in `/etc/security/limits.d/90-realtime.conf`:

```
@pipewire - rtprio 95
```

This lets every program you run ask for that priority, and one that misbehaves can then slow down the
whole system.

## Development

`cargo run --release -p render` writes single notes to WAV files. The scripts in `analysis/` measure
and compare the engines and fit them to recordings.

Tuning, decay, hammers and soundboard are fitted to the
[Salamander Grand Piano](https://github.com/sfzinstruments/SalamanderGrandPiano) by Alexander Holm,
a Yamaha C5, licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The recordings
themselves are not part of this repository.
