# Versions

**Apsi 3.09.5 is the only version offered.** On 19 December 2026 every earlier version, 1.10.0 to 2.6.6, was
withdrawn from apsi.dev: their downloads, documentation and benchmarks were removed, and their history stays in the
[changelog](/changelog/all).

## Why one version

Keeping several versions split the work between them: every fix had to be made, tested and documented more than
once, and people had to choose between versions that each did part of the job. With one version, everything goes
into the one people use:

- 3.09.5 does natively what earlier versions did through a Python host or did poorly: programs, servers, training
  and real-time loops run as machine code built by Apsi's own tool chain (ANX), with no C compiler, LLVM or Python
  needed at run time.
- It fixes the problems reported against earlier versions.
- It receives every update and every security fix from now on ([Security Policy](/security)).

## Moving to 3.09.5

- Programs written for any earlier version (1.10.0 to 2.6.6) run on 3.09.5 unchanged. Install 3.09.5 over the old
  version; the installer replaces it and keeps your settings, libraries and projects.
- Run `apsi test` in a project to check it, and `apsi doctor` to see what the installation can use.
- What changed, in detail: [What's new in 3.09.5](whats-new.md#upgrading) and the [changelog](/changelog).

## What 3.09.5 brings over the earlier versions

| Area | 3.09.5 |
|---|---|
| Running programs | Plain code as machine code by default (loops, recursion, functions without type hints); `apsi build` makes one executable with the runtime and the files the program loads |
| Tool chain | ANX: Apsi's own C compiler, optimiser and linker for Windows, Linux and macOS on x86-64 and ARM64 |
| AI | Training on the card with Apsi's own kernels, the same weights every run; BF16 to FP4 and block formats (MXFP8/6/4, NVFP4) |
| Physics and science | PINNs trained in BF16 and refined to about 1e-10; orbits (`use space`); charts (`use plot`); PDE, quantum, mechanics, statistics |
| Games and graphics | Tiled, mipmapped, anisotropic textures; normal and parallax mapping; image-based light; shadows; models and shapes; frames paced to the screen |
| Libraries | Signed `.apsil` files, pinned publisher keys, look-alike names refused, uploads scanned for malware, `.venv` |
| Real time | Loops at 1000 Hz and more with exact deadlines and real-time priority |
| Python | Conversion of whole projects into a new folder; Python's exact semantics with `use pycompat` |
