# Apsi 3.12.2 documentation

Every page, grouped by what you want to do. New to Apsi? Read **Getting started**, then **Write Apsi your way**.

## Start

| Page | What it covers |
|---|---|
| [Getting started](GETTING-STARTED.md) | install, a first program, a first model and a first library in about ten minutes |
| [Cookbook](COOKBOOK.md) | fifteen complete programs to copy and adapt: classes, files, units, training, an LLM, a web API, databases, tables, video tracking, C, async, tests, PINNs |
| [Write Apsi your way](WRITE-APSI.md) | three ways to write Apsi: like Python, the Apsi way, or mixed |
| [What's new in 3.12.2](WHATS-NEW.md) | Windows 11 and current Linux, hit boxes and game sound, a build with no Python, C to Apsi, faster |
| [What's new in 3.09.5](WHATS-NEW-3.09.5.md) | destructuring everywhere, every printed type is writable, Apsi's own asyncio, the python module, exact errors and audit flags |
| [What's new in 2.6.6](WHATS-NEW-2.6.6.md) | native programs, C and C++, Python habits, real time, PINNs on the GPU, Windows speed, licence 2.2 |
| [Project overview](OVERVIEW.md) | everything Apsi does on one page, commands, examples, source layout |
| [Versions compared](VERSIONS.md) | what 2.6.6, 2.6.2, 2.4.4, 2.0.0 and 1.10.0 can each do |
| [Roadmap](ROADMAP.md) | what came in each version and what comes next |

## Install and build

| Page | What it covers |
|---|---|
| [Install on Windows and Linux](INSTALL.md) | the installers, portable builds, pip, silent install, uninstall |
| [Apsi for Linux](INSTALL-LINUX.md) | every Linux package and how to choose one |
| [Building from source](BUILD.md) | building the installers, the wheel and the Linux packages yourself |
| [Editors](EDITORS.md) | VS Code, Cursor, Windsurf, Sublime, Vim / Neovim, Notepad++, JetBrains, Helix, Zed, Emacs |
| [Troubleshooting](TROUBLESHOOTING.md) | the problems people hit most often, with the commands that fix them |

## The language

| Page | What it covers |
|---|---|
| [Language reference](LANGUAGE.md) | every construct, built-in, module and command, chapter by chapter |
| [Everything on one page](REFERENCE.md) | the whole language for searching with Ctrl+F |
| [From Python](PYTHON.md) | `apsi convert`: Python files and projects with Python's exact behaviour |
| [Numbers](NUMBERS.md) | f64, f32, f16, bf16, FP8, FP6, FP4, int8, int4 |
| [Debugging](DEBUGGING.md) | breakpoints, stepping and variables in VS Code or `apsi debug` |
| [Logging](LOG.md) | `use log`: records, levels, files, `apsi log` |
| [Configuration](ENV.md) | `.env` files, secrets, virtual environments |

## Speed and native code

| Page | What it covers |
|---|---|
| [Native code](NATIVE.md) | `apsi build --native` (one executable, no Python) and `@native` functions |
| [C and C++, other languages](INTEROP.md) | `cload("x.c")`, `use ffi`, Python, PyTorch, JSON APIs |
| [Embedded and binary layouts](EMBEDDED.md) | C structs, device registers, packets |
| [Maximum performance](BEST-PERFORMANCE.md) | the habits that make programs fast, and why |
| [Performance](PERFORMANCE.md) | CPU, GPU, RAM, SSD and number formats measured |
| [Memory](MEMORY.md) | `use memory`: RAM, SSD and GPU memory without running out |
| [Real time](REALTIME.md) | 1–2 kHz control loops, video from VGA to 4K, detection, tracking, cameras, streams, 3-D |

## Games and graphics

| Page | What it covers |
|---|---|
| [Shaders and drawing](SHADERS.md) | shaders in Apsi, `use gfx`: drawing, windows, textures, 2D and steady 3D |
| [Hit boxes](COLLIDE.md) | `use collide`: hit boxes fitted to each model, contacts, rays, sweeps, sliding |
| [Game sound](AUDIO.md) | `use audio`: WAV files with their markers, a mixer with 3D sound and its reach |
| [Game networking](NETGAME.md) | `use netgame`: UDP with an encrypted handshake |

## AI

| Page | What it covers |
|---|---|
| [Building AI](AI.md) | any architecture, your own layers, less memory, pretrained models, serving |
| [Layers](LAYERS.md) | `use layers` reference |
| [Training](TRAINING.md) | steps, checkpoints, exact results, training that resumes |
| [GPU](GPU.md) | language models, weight formats and training on NVIDIA cards |
| [Compute backends](BACKENDS.md) | NumPy, PyTorch (CUDA, ROCm, MPS, XPU) and Apsi's own GPU backend |
| [Your own language model](LLM.md) | `use llm`: data, model, training, chatting |
| [Hugging Face models](HUB.md) | `use hub`: download, tokenize and run models without Python |
| [Model files](MODEL-FILES.md) | GGUF, safetensors, ONNX and Apsi's `.apsim` checkpoints |
| [Graphs](GRAPHS.md) | graph neural networks that reach far |
| [Reinforcement learning](RL.md) | environments, PPO, DQN, GRPO, RLHF objectives |
| [Fewer tokens](TOKENS.md) | `use tokens`: reversible packing for prompts, focus on code |
| [Planning large models](SCALE.md) | `apsi plan` / `use scale`: memory, GPUs and days for 1B–2T models |

## Science

| Page | What it covers |
|---|---|
| [Science, engineering and medicine](SCIENCE.md) | special functions, statistics, signals, mechanics, PDEs, quantum, medicine |
| [Physics-informed networks](PINN.md) | `use pinn`: equations as the loss, also on the GPU in native programs |

## Data and servers

| Page | What it covers |
|---|---|
| [Tables](DATAFRAME.md) | `use dataframe`: a columnar engine |
| [Databases](DATABASES.md) | PostgreSQL, MySQL, MongoDB, Redis and SQLite with nothing to install |
| [Servers](SERVER.md) | `use web`: HTTP and WebSocket servers |
| [Libraries](LIBRARIES.md) | `.apsil` packages: install, pack, publish |
| [Playground](PLAYGROUND.md) | Apsi in the browser |
| [Publishing to apsi.dev](WEBSITE.md) | libraries, releases and benchmarks from the command line |

## Licence and security

| Page | What it covers |
|---|---|
| [Licence (Apsi License 2.2)](../LICENSE) | the licence itself |
| [Licensing in plain words](LICENSING.md) | what you may do, with examples, and the laws behind it |
| [Security policy and model](SECURITY.md) | how to report a vulnerability, and every protection built into Apsi |

## Earlier versions

[What's new in 2.6.6](WHATS-NEW-2.6.6.md) · [What's new in 2.6.2](WHATS-NEW-2.6.2.md) · [What's new in 2.4.4](WHATS-NEW-2.4.4.md) · [Changelog](../CHANGELOG.md)
