# What's new in Apsi 3.12.2

3.12.2 follows 3.09.5 (what came then: [What's new in 3.09.5](WHATS-NEW-3.09.5.md)). Programs written for 3.09.5
run unchanged. Every change, with its measurements: [CHANGELOG.md](../CHANGELOG.md).

## Supported systems

- Windows 11 or later (x64). Windows 10 is no longer supported; the installer refuses it with a message.
- Linux: each distribution's newest release and the two before it (Ubuntu 25.10+, Debian 11+, Fedora 43+, RHEL 9+,
  rolling ones such as Arch). macOS: 27 and 26.
- Processors: 64-bit only, Intel Core i3 12th gen / i5-9400 / i7-8700 / i9-10900 or newer, AMD Zen 3 or newer,
  servers with AVX2 + FMA, Apple Silicon. Graphics: NVIDIA GTX 1660 / RTX 2060 or newer, AMD RDNA 2 (not RX 6500 XT /
  6400), RX 7600+, RDNA 4, Instinct MI100+. The installer and `apsi` refuse other machines ([INSTALL.md](INSTALL.md)).
- The Windows installer no longer brings a C toolchain: ANX, Apsi's own compiler and linker, builds every native
  program. A C compiler of your own is used only when you ask for it (`APSI_BACKEND=c`).

## Games

- **`use collide`** ([COLLIDE.md](COLLIDE.md)): hit boxes fitted to each model (box, sphere, capsule, convex hull,
  triangle mesh, compound), a whole scene in one call with one hit box per object, contacts with depth and
  normal, rays, sweeps that do not pass through thin walls, and a slide-along-walls character move.
- **`use audio`** ([AUDIO.md](AUDIO.md)): WAV files (8/16/24/32-bit and float) with the names inside them (markers,
  loops, tags), parts by marker name, resampling, and a mixer with 3D sound: distance, reach and direction.
- `apsi new mygame --template game`: a project to start from (a player, a level with hit boxes, sound, a test).
- `use gfx`: textures are mipmapped unless you say `mipmaps=false` (no shimmer far away or at a slant), and
  windows are anti-aliased (`aa=4`) unless you say `aa=1`.

## Apsi without Python

- A whole build with no Python: `apsi_native build prog.apsi -o prog` runs the self-hosted front-end, ANX's C
  compiler and ANX's linker as one native program ([SELFHOST.md](SELFHOST.md), [ANX.md](ANX.md)).
- The self-hosted front-end builds with machine code too: `@native` and typed functions, `@gpu` kernels,
  `@kernel` shaders and `parallel for` loops, with the same C as the Python front-end.

## Learning the language (people and AI assistants)

- `apsi guide`: the whole language in one text of about 250 lines (syntax, values, functions, structs, units,
  tensors, errors, modules, commands). `apsi guide --full` adds the complete reference and every built-in and module
  member; `apsi guide --json` gives the same as data (keywords, built-ins with signatures, modules with members,
  commands, error kinds) for an AI assistant or an editor; `apsi guide --topic units` prints one part.
- `apsi doc` now also knows the modules written in Apsi itself: `apsi doc llm`, `apsi doc llm.create`.
- `apsi check` also warns about code that runs but is very likely wrong (W101–W111: code that never runs, a typed
  function that can end without a return, a loop that never ends, "a" + 1, s.strip() with the result thrown away,
  `x is 1`, a dict key written twice, x = x, an `except:` that drops every error). The editor shows them too;
  `--strict` makes them fail the check; `# apsi: allow W103` or APSI_ALLOW=W103 turns one off.
- An error report names its real kind, the one `except` catches: `IndexError: index out of range ...`,
  `ZeroDivisionError: division by zero`, `ValueError: speed must be positive` (it said `RuntimeError: ...` and
  `RuntimeError: ValueError: ...`), the same on every engine.
- Runs started side by side share one runtime build instead of each compiling the runtime (which used all the
  memory on small machines).
- `case Point(x, y):` matches structs (it matched Python classes only), and alternatives that bind the same name
  (`case Circle(r) | Point(r, 0.0):`) work.

## Converting code

- `apsi convert file.c`: C to Apsi ([C.md](C.md)).
- `apsi convert` of Python: more of the standard library in native programs (zlib, gzip, io, csv, base64,
  textwrap, urllib.parse, signal, atexit and more), import cycles, `__getattr__`, and `use pytext` so printed values
  look as in Python ([PYTHON.md](PYTHON.md)).

## Faster

Measured numbers for each change are in the [CHANGELOG](../CHANGELOG.md): matrix products of medium size,
objects with many fields, f-strings, `sorted()`, cached builds, `use pqc`, ANX's register use, and the web server
(fewer instructions per request).

## Tests

`tools\test_all.bat` (Windows) runs the tests with every logical processor but two busy and the GPU tests alone on
the card, in three tiers (main about 2,500 tests, full up to about 22,000, all about 50,000), and writes the time of
every test to test_results/summary.txt ([TESTING.md](TESTING.md)).
