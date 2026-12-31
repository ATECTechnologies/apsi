# Game sound: `use audio`

WAV files with the names inside them, and a mixer with 3D sound. Plain Apsi: the same module in `apsi run` and in
native programs (`apsi/aot/lib/audio.apsi`); the bytes become samples in `pcm_decode` / `pcm_encode`.

```apsi
use audio

print(audio.info("music.wav"))           # format, bits, rate, channels, length, markers, loops, tags
let music = audio.load("music.wav")      # Sound: data is a Float32 tensor [frames, channels], -1..1
let intro = music.section("intro")       # from the marker "intro" to the next marker
let step = audio.load("step.wav")

var mix = audio.Mixer(48000)
mix.play(music, volume=0.5, loop=true)
let v = mix.play(step, position=[4.0, 0.0, -2.0], min_distance=1.0, max_distance=25.0)
mix.listener([0.0, 0.0, 0.0], forward=[0.0, 0.0, -1.0])
let block = mix.render(1024)             # [1024, 2]: the next 1024 frames, mixed
```

## Files

- `audio.load(path)`: WAV (PCM 8, 16, 24 and 32 bits and float 32 and 64 bits, any number of channels,
  WAVE_FORMAT_EXTENSIBLE too) and FLAC (4 to 32 bits, 1 to 8 channels, every prediction and residual coding; its
  Vorbis comments become `sound.tags`). Each FLAC frame's CRC is checked: a damaged or cut file is refused with a
  ValueError, never played as noise. `tests/test_flac.py` compares the samples with ffmpeg's, and corrupts 200
  files to show the decoder refuses without crashing.
- `audio.info(path)`: what is in the file without reading its samples.
- **Names inside the file**: cue points with their labels become `sound.markers` (name -> frame);
  `sound.section(name)` is the part from a marker to the next one. `smpl` loops become `sound.loops`. LIST INFO
  tags (title, artist, comment, ...) become `sound.tags`.
- `audio.save(path, sound, bits=16, float=false)` writes a WAV with its markers and tags. A sound read and saved
  again at its own bits gives the same samples.
- `sound.part(a, b)` (frames), `sound.cut(a, b)` (seconds), `sound.mono()`, `sound.gain(db)`,
  `sound.resample(rate)` (linear), `audio.tone(freq, seconds, rate, shape)` (sine, square, saw, noise).

## The mixer

- `mix.play(sound, volume, pan, loop, position, min_distance, max_distance, rolloff, start)` gives a `Voice`
  (`voice.stop()`, `voice.position = ...`, `voice.volume = ...`).
- Without a position a voice is not in the world (music, interface): `pan` -1 left .. 1 right.
- With a position: full volume up to `min_distance`, then `rolloff` `"inverse"` (as in the real world) or
  `"linear"`, and **silent beyond `max_distance`** (the sound's reach; the inverse curve is faded to 0 there so the
  edge is not heard). Left and right follow the direction across the listener (`mix.listener(position, forward,
  up)`), with equal-power panning.
- `mix.render(frames)`: everything playing, mixed, clipped to -1..1. A change of gain (a voice moving) is ramped
  over the block, so it does not click.

## The speakers

```apsi
let out = audio.output(48000, 2, latency=0.04)   # Linux: ALSA, Windows: waveOut
while game_running:
    out.feed(mix)                                 # as many frames as the device has room for now
    ...
out.close()
```

`out.ok()` is false when there is no sound device (then `feed` and `write` take nothing, and nothing fails).
`out.write(block)` sends a block of samples itself. 16-bit samples; `APSI_AUDIO_DEVICE` names the ALSA device.

## Checked

`tests/test_audio.py`: files written and read back (16 and 24 bits exact, float exact), markers, tags, sections,
resampling, the 3D gains, the reach and looping: the same output in `apsi run` and a native build.

The speakers were checked here on Linux with ALSA's null device and with no sound card (both engines). The
Windows code (waveOut) compiles for Windows with ANX (`tests/test_native_aot.py`) but has not been heard on a
Windows machine yet; macOS has no output yet.

## Not yet

Lossy files (OGG Vorbis, MP3) are not read: convert them to WAV or FLAC.
