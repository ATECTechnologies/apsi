# Testing Apsi

```
tools\test_all.bat                  # Windows: the full tier (up to about 22,000 tests)
tools/test_all.sh                   # Linux / macOS
python tools/run_tests.py --tier main          # about 2,500 tests (every hand-written test, a sample of the generated ones)
python tools/run_tests.py --tier all           # every generated case too (about 50,000)
python tools/run_tests.py --files test_cli test_lsp    # only these files
python tools/run_tests.py -k collide           # only tests whose names match
python tools/run_tests.py --no-gpu             # leave out the files that use a card
```

## The tiers (`APSI_TEST_TIER`, tests/tiers.py)

| tier | tests (collected) | what it is |
|---|---|---|
| `main` | about 2,800 | every hand-written test, 300 cases of the case matrix, 250 of the wider matrix |
| `full` (default) | about 19,500 | the case matrix whole, 6,000 cases of the wider matrix, 2,000 generated programs built natively |
| `all` | about 50,800 | every generated case |

The samples are spread evenly over each generated list and are the same in every run, so a case keeps its id: run it
alone with `pytest tests/test_matrix_extra.py -k x_int_123`. `pytest tests` without the runner uses the same tiers.

## How the runner uses the machine

- **Processors.** Test files run side by side, as many as the logical processors minus two (`--workers N` to choose):
  10 on a 6-core / 12-thread Ryzen 5 5500, so one core and its two threads stay free. Each file is one pytest
  process, so a file's shared builds (the case matrix's batches) are made once. Inside a worker, builds use one
  processor (`APSI_ANX_PROCS=1`, `APSI_X64_JOBS=1`, `APSI_NATIVE_JOBS=1`): the machine is busy without running more
  compilers than it has processors.
- **Order.** The longest files start first (the times of the last run, `test_results/durations.json`), so the run
  does not end waiting on one long file.
- **The GPU.** The files that use a card (CUDA / NPTX, Vulkan: `GPU_FILES` in tools/run_tests.py) run after the
  others, one at a time, with the card and every processor to themselves. On a machine without a card they skip.

## What comes out (`test_results/`)

- `summary.txt`: passed / failed / skipped per file with its time, the time per area (generated cases, native / AOT,
  GPU, tools / CLI / editors, language, other), the 30 slowest tests and every failure with its message.
- `results.json`: the same as data, with the outcome and seconds of every test.
- `logs/FILE.txt` and `logs/FILE.xml`: each file's whole pytest output and its JUnit report.

The exit code is 0 only when nothing failed (a file that could not run counts as a failure).
