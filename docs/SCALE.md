# Planning large models: `apsi plan` and `use scale`

Training a 21B, 500B, 1T or 2T-parameter model is decided by arithmetic before any code runs: how much memory each
GPU needs, how the model must be split, how many GPUs, and how many days. `apsi plan` does that arithmetic.

```text
$ apsi plan 1T --active 32B --tokens 15T --precision fp8
Training plan: 1T params (32B active), 15T tokens: 520 x H100 (65 nodes), 8x1x65 TPxPPxDP, none recompute, 68 GB/GPU, 89.3 days at 40% MFU

  Model       1T parameters, 32B active per token (MoE)
  Data        15T tokens (~55,879 GB as 32-bit token ids), 3,576,279 steps of 4.19M tokens
  Hardware    520 x H100 (80 GB) in 65 node(s)
  Layout      TP 8 x PP 1 x DP 65 (tensor x pipeline x data parallel), ZeRO-3/FSDP sharding
  Memory/GPU  68 GB (model states in total: 14,901 GB)
  Duration    89.3 days
  Serving     931 GB weights in fp8 + KV cache -> 13 x H100
```

| Option | Meaning |
|---|---|
| `PARAMS` | total parameters: `21B`, `500B`, `1T`, `2T`, … |
| `--active N` | active parameters per token for mixture-of-experts models (compute uses these, memory uses all) |
| `--tokens N` | training tokens (default 20 per active parameter, the Chinchilla-optimal amount) |
| `--gpu NAME` | `H100` (default), `H200`, `B200`, `GB200`, `A100`, `A100-40`, `L40S`, `MI300X`, `MI325X`, `RTX5090`, `RTX4090`, `RTX3090`, `GTX1660` |
| `--gpus N` / `--days D` | the GPUs you have, or a target duration (default 90 days) |
| `--precision bf16\|fp8`, `--optimizer adamw\|adam8bit\|sgd`, `--seq`, `--layers`, `--width`, `--mfu` | the rest of the setup |

The same from a program: `use scale`, then `plan("2T", gpu="B200", precision="fp8")`, `inference("70B",
precision="fp8")`, `gpu_table()`.

## How it is computed

- **Compute:** 6·N·D + 12·L·d·s·D FLOPs (N active parameters, D tokens, L layers, d width, s sequence length),
  divided by GPUs × peak × MFU (40 % by default, typical of well-tuned large runs).
- **Model states:** 16 bytes per parameter with mixed-precision AdamW (BF16 weights and gradients, FP32 master
  weights and two moments), sharded over every GPU (ZeRO-3 / FSDP); 10 bytes with 8-bit Adam.
- **Activations** (Korthikanti et al. 2022): per layer and micro-batch s·b·d·(34 + 5·a·s/d) bytes without
  recomputation, 34·s·b·d with selective and 2·s·b·d with full recomputation, divided by tensor parallelism.
- **Layout:** the planner tries every tensor-parallel degree (within one NVLink domain), pipeline depth and
  recomputation level, keeps those that fit in 90 % of GPU memory and whose data parallelism is not wider than the
  batch, and picks the one that meets the target with the fewest GPUs, counting recomputation and pipeline idle time.
- **Honest limits:** clusters are capped at 200,000 GPUs (`max_gpus=`); when a target cannot be met the plan says so
  and gives the fastest layout. Real runs differ with the framework and the network.

## What the numbers say

| Model | Plan (H100 unless noted, 90-day target) |
|---|---|
| 21B dense, 420B tokens | 20 GPUs, about 88 days |
| 70B dense, 1.4T tokens | 208 GPUs (8 × 26), about 89 days |
| 1T MoE, 32B active, 15T tokens, FP8 | 520 GPUs, about 89 days |
| 2T MoE, 64B active, 1.28T tokens, B200 FP8 | 226 B200, about 15 days |
| 2T dense, 40T tokens, B200 FP8 | 31,248 B200, about 103 days |
| 2T dense, 40T tokens | needs a ~200,000-GPU cluster for ~500 days: this is why models of this size are mixture-of-experts |

Training itself runs on PyTorch (`fit(…, backend="torch")` on one GPU, or `torch_module(model, params)` with
PyTorch FSDP / DDP across many GPUs, see [`BACKENDS.md`](BACKENDS.md)); your own numeric kernels run with `@native`
and `@gpu` ([`NATIVE.md`](NATIVE.md)).

## Worked example: comparing sizes before choosing one

The size of a model is a budget decision. The same 500 billion training tokens and a 60-day target, for three
sizes — from a program, so the table can go straight into a report:

```apsi
# what does each size cost to train and to run? 7B, 9B and 24B side by side
use scale

print(f"{'size':>5} {'H100s':>6} {'days':>6} {'GPU-hours':>10} {'GB/GPU':>7} | {'run in fp8':>10}")
for size in ["7B", "9B", "24B"]:
    let p = plan(size, tokens="500B", gpu="H100", days=60)
    let r = inference(size, precision="fp8")
    print(f"{size:>5} {p.gpus:>6} {p.days:>6.1f} {p.gpu_hours:>10,} {p.memory_per_gpu_gb:>7.1f} | {r.total_gb:>7.1f} GB")
```

```text
 size  H100s   days  GPU-hours  GB/GPU | run in fp8
   7B     12   59.0     17,007    59.2 |     9.0 GB
   9B     16   56.7     21,786    71.0 |    11.0 GB
  24B     40   58.0     55,645    65.5 |    25.5 GB
```

* Training cost grows with the size: the 24B model needs about 3.3 times the GPU-hours of the 7B one for the same
  data.
* Running it is a different question: in FP8 a 7B or 9B model fits one 12 GB card with its key/value cache
  (9.0 and 11.0 GB); 24B needs about 25.5 GB, so a 24 or 32 GB card, or `gpu_weights=` to keep part of the weights
  in RAM ([Hugging Face models](HUB.md)).
* `plan` returns a record with every number (`layout`, `steps`, `model_states_gb`, `notes`); print `p.summary`
  for the one-line version, or `print(p)` for all of it.
* These are estimates from the formulas above, at 40 % MFU. Measure the first hundred steps of a real run and pass
  the measured `mfu=` to plan the rest.
