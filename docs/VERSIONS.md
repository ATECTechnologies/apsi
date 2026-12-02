# Versions: what each one can do

| | **2.6.6** (current) | **2.6.2** | **2.4.4** | **2.0.0** | **1.10.0** |
|---|---|---|---|---|---|
| AI training on the card | as 2.6.2 | exact on any number of cards, the same weights every run, `steps=`, checkpoints that resume bit for bit, a NaN guard, any optimizer / loss / layer, `gpu_tensor`, physics-informed networks | Apsi's own kernels, faster than PyTorch on the models it supports | — | — |
| Heterogeneous graphs | as 2.6.2 | `hgt`, `typed_linear`, `typed_norm` | — | — | — |
| Tokenizers | as 2.6.2 | `data.train_tokenizer` (byte-level BPE) | Hugging Face tokenizers (read) | — | — |
| Engines | `apsi run` as 2.6.2, plus **native programs** (`apsi build --native`): Apsi → C → machine code with Apsi's own runtime, no Python inside | as 2.4.4 | bytecode engine + native compiler + Python-exact mode (`use pycompat`) | bytecode engine **+ native compiler** (`@native`, LLVM machine code), `parallel for`, NVIDIA GPU kernels | bytecode engine |
| Speed on the [benchmarks](/benchmarks) | as 2.6.2 | as 2.4.4 | as 2.0.0; HTTP server about 3× faster, cold compile 32 % faster | next to C, C++, Rust; ahead of Go | about 500× slower than 2.0.0 (geometric mean; 12× to 2,400× per program) |
| Errors | as 2.6.2; native programs report errors the same way | as 2.4.4 | as 2.0.0, plus `except*` and exception groups | `try / except / else / finally`, `raise`, Python kind names | `error("…")` stops the program |
| Generators, `*args/**kwargs`, operator methods on structs | as 2.6.2 | as 2.4.4 | yes, plus real classes, `with`, `match`, `async` | yes | no |
| C and C++ | `cload("file.c")` / `cload("file.cpp")`: the source file, compiled for you | shared libraries (`cload("lib.so")`) | as 2.0.0 | shared libraries | — |
| Python conversion | as 2.6.2 | as 2.4.4 | **byte-identical behaviour** for any Python 3.13 program (verified on 34 standard-library modules) | keeps exceptions, generators, classes with operators, `for … else`, pure stdlib modules | core language and numpy; exceptions become comments |
| PyTorch | as 2.6.2 | as 2.4.4 | as 2.0.0 | exact conversion of whole training programs, native layers/optimizers/schedulers | `use nn` and `use layers` (PyTorch backend), conversion of models |
| Reinforcement learning, science modules | as 2.6.2 | as 2.4.4 | as 2.0.0 | `use rl`, special functions, statistics, DSP, PDE, quantum, mechanics, medical, lab | AI and physics basics |
| Large models | as 2.6.2 | as 2.4.4 | as 2.0.0 | `apsi plan`, model files (GGUF, safetensors, `.apsim`), sharding | — |
| Libraries (`apsi install / pack / publish / yank / unpublish`) | as 2.6.2 | as 2.4.4 | as 2.0.0 | yes | yes |
| Website commands (`apsi release …`) | as 2.6.2 | as 2.4.4 | as 2.0.0 | yes | yes |
| Standard modules | as 2.6.2; in native programs: `math`, `random`, `io`, `sys`, `collections`, `nn`, `physics.constants`, the program's own modules | as 2.4.4, plus `tokens.focus`, `data.train_tokenizer`, `gpu_tensor` | 44 modules, 1151 members, 315 built-ins | 34 modules, 833 members, 253 built-ins | 22 modules, 360 members, 201 built-ins |
| Real time, video | as 2.6.2 | as 2.4.4 | `use rt`: 1–2 kHz loops, video 640×480 → 4K at any size | — | — |
| RAM / SSD / GPU management | as 2.6.2 | as 2.4.4 | `use memory` | — | — |
| Fewer AI tokens | as 2.6.2 | `use tokens`, plus `focus` / `fit_chat` (built on code and text graphs) | `use tokens` (exactly reversible) | — | — |
| Tables, databases | as 2.6.2 | as 2.4.4 | `use dataframe`, `use db` (PostgreSQL, MySQL, MongoDB, Redis, SQLite) | — | — |
| WebSocket, `.env`, debugger | as 2.6.2 | as 2.4.4 | yes | — | — |
| Documentation | [2.6.6 docs](/docs) | [2.6.2 docs](/docs/2.6.2) | withdrawn: [changelog](/changelog/2.4.4) | withdrawn: [changelog](/changelog/2.0.0) | withdrawn: [changelog](/changelog/1.10.0) |

## Which one should I use?

**2.6.6** for everything new. Programs written for 2.6.2, 2.6.0, 2.4.4, 2.0.0 and 1.10.0 run on 2.6.6 unchanged — each version
only adds.

Keep **2.0.0** or **1.10.0** only if a machine cannot install 2.0.0's native compiler dependency (`llvmlite`); even then 2.0.0
works without it, on the bytecode engine, so the reasons are rare.

## Moving from 2.4.4 to 2.6.0

Install 2.6.0 next to 2.4.4 (or in its place) and run `apsi test`. Nothing needs changing. Training on the GPU now
gives the same weights every run and on any number of cards; results can differ from 2.4.4 in the last bits, towards
the exact values. For long runs add `steps=`, `checkpoint=` and `save_every=` ([TRAINING.md](TRAINING.md)).

## Moving from 2.0.0 to 2.4.4

Install 2.4.4 (it replaces 2.0.0) and run `apsi test`. Python files you converted with 2.0.0 can be converted again
(`apsi convert file.py`) to get Python's exact behaviour.

## Moving from 1.10.0 to 2.0.0

1. Install 2.0.0 (it replaces 1.10.0).
2. Run your tests: `apsi test`.
3. Add `@native` to the functions that do the heavy loops — see [maximum performance](/docs/best-performance).
4. If you used `error()` for things you would like to recover from, switch to `raise` and `try / except`.
