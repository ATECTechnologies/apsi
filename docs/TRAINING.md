# Training that finishes: steps, checkpoints, exact results, no surprises

This page explains how Apsi (since 2.6.2) keeps a training run **correct, repeatable and alive**: training by steps,
checkpoints that resume to the exact bit, protection against crashes and bad batches, the same weights on any
number of cards, and the settings that control all of it. Every setting has a safe default; this page tells you
what each one does, why it matters, and what you give up if you turn it off.

- [1. Quick start](#1-quick-start)
- [2. Training by steps](#2-training-by-steps)
- [3. Checkpoints and exact resume](#3-checkpoints-and-exact-resume)
- [4. Crash protection](#4-crash-protection)
- [5. Exact and repeatable results](#5-exact-and-repeatable-results)
- [6. Speed: what keeps the card busy](#6-speed-what-keeps-the-card-busy)
- [7. Your own tokenizer](#7-your-own-tokenizer)
- [8. The settings file](#8-the-settings-file)
- [9. What happens if you turn things off](#9-what-happens-if-you-turn-things-off)
- [10. Checking your card](#10-checking-your-card)
- [11. How much card memory a model needs](#11-how-much-card-memory-a-model-needs)
- [12. When something goes wrong](#12-when-something-goes-wrong)
- [13. Recommended settings](#13-recommended-settings)
- [14. Batches made while training](#14-batches-made-while-training-later-and-the-weights-of-the-moment)
- [15. Steps of their own length](#15-steps-of-their-own-length-and-parts-that-step-every-batch)
- [16. Half the optimizer's memory](#16-half-the-optimizers-memory-statebf16)
- [17. Your program's own state in the checkpoint](#17-your-programs-own-state-in-the-checkpoint-state)

---

## 1. Quick start

```apsi
use layers
use data
use nn

let tok = data.train_tokenizer("corpus/*.txt", vocab_size=16000)        # your own tokenizer, in seconds
tok.save("tokenizer.json")
let ds = data.text_dataset("corpus/*.txt", tokenizer=tok, seq_len=512)
let batches = [b for b in (ds |> batch(16))]

let lm = transformer_lm(tok.vocab_size, d=512, heads=8, layers=8, context=512)
let r = fit_batches(lm, lm.init(seed=0), batches, loss="cross_entropy", opt=adamw(lr=3e-4),
                    steps=20000,                      # stop after 20 000 optimizer steps
                    checkpoint="run.npz",             # saved every 500 steps, at the end and on any stop
                    save_every=500,
                    clip=1.0)
```

Run it. Stop it at any time (Ctrl+C, a power cut, a driver reset). Run **the same line again** and it continues from
the last checkpoint with the same weights, the same optimizer state and the same position in the data: the result
is bit for bit the result of one uninterrupted run.

## 2. Training by steps

`steps=N` trains for N optimizer steps instead of a number of epochs. It is the natural unit for large data sets
(an epoch may be hours), for learning-rate schedules (`schedule=fn(s) => cosine_lr(s, N, …)`), and for comparing
runs. The data is taken in order, epoch after epoch, as long as it takes.

| Argument | Meaning |
|---|---|
| `steps=N` | train N optimizer steps (`epochs` is then ignored) |
| `accumulate=A` | one step = A batches, their gradients averaged (a larger batch in the same memory) |
| `callback=fn(r)` | after every epoch: `r.epoch`, `r.step`, `r.loss` |
| `every=` | how often a line is printed |

With `accumulate=A` the A batches of a step are summed **exactly** (see section 5), so a step of 4 batches of 8 is
the same as one batch of 32 — on one card or many.

## 3. Checkpoints and exact resume

`checkpoint="file.npz"` turns on saving. A checkpoint holds:

- the weights (and, for optimizers that step on the processor, the float64 master copy);
- the optimizer's state: Adam's two moments, SGD's velocity, the step counter (for Adam's bias correction);
- the carried rounding error of compensated updates (section 5);
- the position in the data: the epoch and the batch the next step starts with.

It is written with a temporary name and then renamed, so a crash while saving never leaves a broken file. When
`resume=true` (the default) and the file exists, training continues from it. A checkpoint of a different model is
refused with a clear message instead of loading the wrong weights.

| Argument | Default | Meaning |
|---|---|---|
| `checkpoint=` | none | the file |
| `save_every=K` | none | also save every K steps (always saved at the end and on any stop) |
| `resume=` | `true` | continue from the file when it exists; `false` starts over (and overwrites it) |

**Why it matters:** long runs fail for reasons that have nothing to do with your model (a driver update, a sleeping
laptop, a full disk somewhere else). Without a checkpoint everything since the start is lost. With one, at most
`save_every` steps are repeated, and the result is the same as if nothing had happened.

Works with `fit_batches` on the GPU trainer (one card) and on NumPy. On several cards use `epochs=` for now.

## 4. Crash protection

Three layers of protection are on by default.

**A bad batch cannot ruin the weights.** If a step's gradient contains inf or NaN (an overflow, a division by zero in
your loss, a corrupt sample), the step is skipped: the weights, the optimizer's moments and the carried rounding error
stay exactly as they were, and training continues with the next batch. On the card the check is part of the
optimizer kernel itself (one sum of squares of the gradient per step, no extra copy). `APSI_GPU_GUARD=0` turns it off.

**A stop keeps what was learned.** When training stops for any reason — an error on the card, an error in your own
loss, Ctrl+C — and `checkpoint=` is set, the last complete step is saved before the error is shown. Run the same
call again to continue.

**Errors say what to do.** Running out of memory names the memory in use, what was asked for, and the ways out
(a smaller batch, fewer layers, a shorter context, `accumulate=`, more cards). A checkpoint of another model, a
missing card, an unsupported option: each has a message that says what happened and what to change.

## 5. Exact and repeatable results

Rounding is not noise you have to accept. Apsi removes it where it changes results:

| What | How | Setting |
|---|---|---|
| **The same weights every run** | no atomic additions anywhere in training: every sum is added in a fixed order (column sums, embedding gradients, losses, sums of squares, split products, attention's backward) | `APSI_GPU_DETERMINISTIC` (default on) |
| **The same weights on 1 or 8 cards** | the gradients of a step's batches, of copies of the model and across cuts are summed in double-float (an error-free TwoSum, rounded once at the end) | `exact_sums=` / `APSI_GPU_EXACT_SUMS` (default on below 2 B parameters) |
| **Small updates are not lost** | each weight carries the rounding error of its last update into the next one (compensated summation): 300 Adam steps of 1e-9 move a weight of 1 by 3e-7, a plain float32 update not at all | `compensated=` / `APSI_GPU_COMPENSATED` |
| **Accurate math on the card** | the cross-entropy's exp and log, tanh gates and the element-wise functions use accurate algorithms (Cody-Waite reduction, a Newton step, float64 where it is one number) instead of the fast approximate instructions | always |
| **Optimizers on the processor** | keep a float64 master copy of the weights, as NumPy does | always |

What this buys you: a bug you see once you can see again; a change in your model shows up as a change in the result
and not as run-to-run noise; adding cards makes training faster without making it different; and very long runs with
small learning rates still learn.

The cost is small: a few percent of a step (measured on an RTX 3060, the deterministic reductions are now one launch
each — the parts are added by the last block to finish, in order — so they cost about the same as the atomic ones).
Each setting can be turned off; section 9 says what changes.

## 6. Speed: what keeps the card busy

The card is fastest when it never waits for the processor. Since 2.6.2:

- **Copies are queued, not waited for.** Inputs go through pinned memory and are queued behind the kernels already
  running (`APSI_GPU_ASYNC_COPY`, default on), so the processor prepares the next batch while the card works.
- **Losses stay on the card** until the end of the epoch (`fit_batches`); nothing reads a number back every step.
- **Gates stay on the card:** tanh gates are computed, applied and differentiated by kernels, not read back.
- **One launch per reduction:** sums finish in the last block of the same kernel; split-k products add their parts
  in the last part of each tile (no second kernel).
- **Large outputs stay on the card with your own loss:** a loss function can say which of its outputs is a plain
  cross-entropy (`loss.on_card`); that part runs on the card and only the small outputs go to the processor. A
  language model's logits then never leave the card.
  `layers.card_loss(output, rest)` builds such a loss for a dag with several outputs: the cross-entropy of
  `output` against the targets' `labels` stays on the card, and `rest(outputs, targets)` adds the heads' losses
  (targets: a record, e.g. `record(labels=next_tokens, valid=scores)`).

Measured on an RTX 3060 (a 2-layer transformer, 128 wide, 8 × 128 tokens a step, best of several runs on a desktop
in use): 5.3–6.0 ms a step before these changes, 4.0–4.7 ms after, with the same weights every run. Single runs vary
by about ±15 % with what else the computer is doing; `tools\flow_bench.bat` measures it on yours.

## 7. Your own tokenizer

`data.train_tokenizer(source, vocab_size=…)` trains a byte-level BPE tokenizer (the kind GPT-2, Llama 3 and Qwen
use) on files, globs, folders, records or strings — the same sources `text_dataset` reads.

```apsi
use data
let tok = data.train_tokenizer("corpus/", vocab_size=32000, verbose=true)
print(tok.vocab_size, tok.encode("Hello"))
tok.save("tokenizer.json")                          # loads in Apsi (hub.tokenizer_from_file) and in Hugging Face
```

It is fast because the text is split into pre-tokens once and only distinct pre-tokens with their counts are kept;
a merge touches only the words that contain the pair, and the best pair comes from a heap. With Hugging Face
`tokenizers` installed (`pip install tokenizers`), training runs in its Rust trainer, several times faster again,
with the same file format (`engine="apsi"` keeps it in Apsi). The two agree on more than 95 % of the merges (ties
are broken differently) and give the same number of tokens within 2 %. The same corpus always gives the same
tokenizer.

| Argument | Default | Meaning |
|---|---|---|
| `vocab_size` | 8000 | including the 256 bytes and the special tokens |
| `min_frequency` | 2 | pairs seen fewer times are not merged |
| `special_tokens` | `["<\|endoftext\|>"]` | added at the end of the vocabulary |
| `lower` | false | lower-case the text first |
| `format`, `field`, `template`, `text_split` | as in `text_dataset` | how records become text |
| `engine` | `"auto"` | `"rust"`, `"apsi"` |

## 8. The settings file

Every setting on this page is an environment variable with a safe default. `config/apsi-training.env` lists them
all with their defaults and a line about each; copy it next to your program, change what you need, and run
`apsi run train.apsi --env-file apsi-training.env`. Nothing in it is required: an empty file gives the defaults.

## 9. What happens if you turn things off

| Turned off | What you gain | What you lose |
|---|---|---|
| `APSI_GPU_GUARD=0` | one sum of squares per step (a fraction of a percent) | one NaN batch can turn every weight into NaN |
| `APSI_GPU_DETERMINISTIC=0` | the fused attention's backward in one kernel instead of two (a few percent of attention's time) | two runs of the same training can end with slightly different weights |
| `APSI_GPU_EXACT_SUMS=0` | 8 bytes per parameter of memory | accumulated batches and several cards round differently from one large batch on one card |
| `APSI_GPU_COMPENSATED=0` | 4 bytes per parameter of memory | updates far below a weight's float32 step are lost (long runs, small learning rates) |
| `APSI_GPU_ASYNC_COPY=0` | 64 MB of pinned memory | every copy to the card waits for it |
| no `checkpoint=` | no files written | a crash loses the whole run |

None of these changes what your program means: the same code runs, the results differ only as the table says.
Performance can drop somewhat with protections off in unusual cases (for example a NaN batch that ruins a run is
the most expensive outcome of all), and stability is always kept as high as possible.

## 10. Checking your card

`apsi gpu bench check` (Windows: double-click `tools\gpu_check.bat`, the report goes to `gpu-check.txt`) compares
every kernel on your card with the exact reference, trains heterogeneous graph models twice and checks the weights are identical, trains a
transformer on the fused attention twice (identical again) and measures a step. `tools\flow_bench.bat` measures
where a step's time goes (queued against waiting copies, the kernels on the card).

## 11. How much card memory a model needs

For each parameter, training on the card keeps:

| What | Bytes | When |
|---|---|---|
| the weight (float32) | 4 | always |
| its gradient | 4 | always |
| Adam's two moments | 8 (4 with `state="bf16"`) | `adam`, `adamw` (SGD with momentum: 4, plain SGD: 0) |
| the carried rounding error of the update | 4 | compensated updates, on below 2 B parameters |
| the double-float gradient sum | 8 | exact sums, on below 2 B parameters, with `accumulate` > 1 or several cards |

So AdamW with every protection on needs about 28 bytes per parameter, plus the activations of one micro-batch
(which grow with batch size × sequence length × width × layers). A 125 M-parameter model: about 3.5 GB before
activations, comfortable on a 12 GB card.

On several cards the model is cut into stages, so each card keeps these bytes for its own stage only, and copies of
a stage share its optimizer moments. Above 2 B parameters the two protections are off by default, so AdamW needs
16 bytes per parameter, and 12 with `adamw(lr, state="bf16")` (the moments in bfloat16 with stochastic rounding, on
one card or several). For example, 24 B parameters on three 180 GB cards: 24 B × 12 bytes / 3 cards = 96 GB of
model state per card, which leaves room for the activations. At 28 bytes per parameter (every protection on) the
same model needs 224 GB per card, which does not fit.

`steps=`, `checkpoint=`, `save_every=` and `resume=` work the same on several cards as on one. A checkpoint keeps every
weight by its place in the model, so a run can be resumed on another number of cards, or moved from one card to
several and back:

```
let r = fit_batches(model, p, data, opt=adamw(1e-4, state="bf16"), device="cuda:all", steps=200000,
                    checkpoint="run.npz", save_every=500)        # run again after a stop: it resumes at the last save
```

### Activations: recomputed when they do not fit (`recompute=`)

The activations of a deep model are usually most of the memory: a graph layer keeps, per node, its keys under every
relation; an attention layer its scores; every block its inputs and outputs. With `recompute="auto"` (the default on
a card), the first training step keeps only the input and the output of each block (residual and transformer blocks,
`hgt`, `global_attention`, graph transformer layers) and runs the block's forward again in backward, in buffers that
every recomputed block shares. That step measures what each block would keep; from the second step on, the blocks
that fit under 85 % of the card's memory keep their activations (the last blocks first, since backward needs them
first) and only the rest are recomputed. The memory of the largest batch in the data is what has to fit, not the
first one's. A batch that is larger than any planned for (one made while training, `record(later=)`, or a larger
graph) plans again before it runs: the blocks that no longer fit are recomputed from then on and their buffers go back
to the card, so a run whose batches grow does not run out of memory. The training log says what was chosen:

```
card memory: 9.84 of 12.0 GB at the peak; 41 of 89 blocks recomputed in backward
```

The results do not change: recomputation repeats exactly the same kernels and the same dropout masks, so the losses
and the weights are the same to the last bit as keeping everything. A recomputed block costs about a third more work
(its forward runs twice).

| Setting | What it does |
|---|---|
| `recompute="auto"` (default) | measure, then recompute only what does not fit |
| `recompute=true` | recompute every block (least memory) |
| `recompute=false` | keep every activation (fastest when it fits) |
| `checkpoint(layer)` | this layer is always recomputed, whatever the setting |
| `APSI_RECOMPUTE=auto/1/0` | the same, for a whole run |
| `APSI_GPU_MEMORY_TARGET=0.85` | the share of the card's memory the plan aims for |

On Windows the driver can lend the card part of the computer's memory when the card is full; the program then keeps
running, many times slower, and the computer's memory fills up (and with it the swap file on the disk). Apsi says so
when it happens (`note: … GB asked of a 12.0 GB card`); with the default `recompute="auto"` it should not.

When the card still runs out, the error says how much was in use; then lower the batch size and raise `accumulate`
(the result is the same, bit for bit), or split the model with `device="cuda:all"`.

## 12. When something goes wrong

| What you see | The usual cause | What to do |
|---|---|---|
| The loss stays exactly the same number | every step was skipped by the guard: the gradient is inf/NaN every time | check the data and the loss (a log of 0, a division by 0, labels out of range); `APSI_GPU_GUARD=0` shows where the NaN first appears |
| The loss is `nan` in the history | a NaN in the **loss** of a batch (the guard protects the weights, not the reported loss) | the same checks; the weights are still finite |
| "the checkpoint … is of a model with N weights" | the file belongs to another model or another size | another `checkpoint=` path, or `resume=false` to start over |
| "the checkpoint … is of another model" | the file's weights (their number and sizes, in model order) differ from this model's | another `checkpoint=` path, or `resume=false` to start over |
| "the card ran out of memory" | the model, the optimizer state and the activations do not fit | `recompute=true`; a smaller batch and a larger `accumulate` (the same result); several cards (`device="cuda:all"`) |
| Training is very slow and the computer's memory is full | Windows lent the card the computer's memory (a "note: … GB asked of a … GB card" line) | `recompute=true`, or a smaller batch with a larger `accumulate` |
| Two runs on the card differ | `APSI_GPU_DETERMINISTIC=0`, or a different number of cards with exact sums off | turn both back on (the defaults) |
| Training became slower over a long run | the card reached its temperature limit (77 °C) and was slowed to stay there | better airflow, or a power limit (`APSI_GPU_POWER`, `apsi gpu setup`) that keeps the speed steady |
| A resumed run differs from one long run | the data changed between the runs (a different file list or order) | resume with the same `batches` (a function of the epoch is fine if it is deterministic) |

## 13. Recommended settings

| Situation | Settings |
|---|---|
| Experimenting on a small model | the defaults; `epochs=` and `verbose=true` |
| A run of hours or days | `steps=`, `checkpoint=`, `save_every=` about every 10–30 minutes of training |
| A model larger than one card | `device="cuda:all"`, `stages=` the fewest cards it fits on, `accumulate=` for the batch size you want |
| Comparing two ideas fairly | the defaults (deterministic): any difference in the result comes from the idea, not from chance |
| Fine-tuning | `train_only=` the parts to learn, a learning rate 5–10× lower than for training from scratch |
| The fastest possible step, reproducibility not needed | `APSI_GPU_DETERMINISTIC=0` (attention's backward in one kernel); keep the guard on |

## 14. Batches made while training (`later=`), and the weights of the moment

A batch list may hold `record(later=fn)`: training calls `fn()` when it reaches that place and trains the batches
it returns there. Inside, `training_params()` gives the weights as they are at that moment, so the data can depend
on the model — samples it writes itself, scored and learned from (reinforcement learning), or a curriculum that
follows the loss:

```apsi
fn rollouts():
    let p = training_params()                     # the weights of this very moment
    let answers = sample_answers(p)               # your own code: generate, score, build batches
    return answers                                # trained right here, before the next batch of the list

fn batches(epoch):
    return [next_batch(), record(later=rollouts), next_batch()]

fit_batches(model, params, batches, loss, opt=adamw(lr=3e-4), steps=10000)
```

`training_update(new_params, only=["router.gate"])` writes some weights back (a part with an optimizer of your
own). `record(later=fn, end_step=true)` ends the optimizer step after its batches.

## 15. Steps of their own length, and parts that step every batch

`accumulate=0`: a step ends at the batch whose targets have `end_step=true`; every batch divides its gradient by
its own `step_items`. A parameter group with `every="batch"` steps after every batch with its own AdamW settings
(`hold=true` in a batch's targets keeps its gradient for the next batch):

```apsi
let groups = [record(params=["decoder"], lr=2e-4, every="batch"), record(params="*", lr=6e-4)]
fit_batches(model, params, batches, card_loss(0, rest, weights="weights", scale="scale"), opt=adamw(lr=6e-4),
            groups=groups, accumulate=0, steps=20000)
```

## 16. Half the optimizer's memory: `state="bf16"`

`adamw(lr=3e-4, state="bf16")` keeps both moments in bfloat16 with stochastic rounding: 4 bytes per weight less on
the card (1.3 GB less for a 330 M model), the update itself in float32. Training follows the float32 moments closely
(the self-test checks the two loss curves within 2 %), and checkpoints keep the 16-bit moments.

## 17. Your program's own state in the checkpoint: `state=`

```apsi
let store = {"buffer": []}                        # (what your batches read and add to)
fn keep_get():
    return json_str(store)
fn keep_set(text):
    store["buffer"] = json_parse(text)["buffer"]
let keep = record(get=keep_get, set=keep_set)
fit_batches(model, params, batches, loss, steps=50000, checkpoint="run.npz", save_every=500, state=keep)
```

With it, the random generators and the parameter groups' step counts, a resumed run continues exactly as one
uninterrupted run, even when the batches depend on that state.

## Worked example: stop, resume, and check that nothing changed

The claim "resuming gives the same result as one uninterrupted run" can be checked on any machine in a second.

```apsi
# stop a training run half-way, continue it, and check it equals one run without a stop
use layers
use nn

let X, y = make_moons(256, noise=0.1, seed=3)
let batches = [record(x=X[i:i + 32], y=y[i:i + 32]) for i in range(0, 256, 32)]
let net = mlp([2, 32, 2])

fn run(steps, ckpt) = fit_batches(net, net.init(seed=0), batches, loss="cross_entropy", opt=adam(lr=1e-2),
                                  steps=steps, checkpoint=ckpt, verbose=(ckpt != none))

let first = run(20, "run.npz")          # stops after 20 steps (as if the machine went off)
let rest = run(50, "run.npz")           # the same call with the final step count: continues at step 21
let whole = run(50, none)               # one run without a stop

let a = net(rest.params, X)
let b = net(whole.params, X)
print("largest difference:", max(abs(a - b)))
```

```bash
apsi run resume.apsi --allow-read --allow-write
```

```text
epoch    0  loss 0.65321  (8 batches, step 8)
epoch    1  loss 0.39923  (8 batches, step 16)
epoch    2  loss 0.20594  (4 batches, step 20)
resumed from run.npz: step 20, epoch 2, batch 4
epoch    2  loss 0.46280  (4 batches, step 24)
epoch    3  loss 0.32598  (8 batches, step 32)
epoch    4  loss 0.32408  (8 batches, step 40)
epoch    5  loss 0.31617  (8 batches, step 48)
epoch    6  loss 0.52717  (2 batches, step 50)
largest difference: 0.0
```

* The second call is the same line with the final step count. It finds `run.npz`, says where it continues
  (step 20, in the middle of epoch 2) and goes on from the next batch, not from the start of the epoch.
* The outputs of the resumed model and of the uninterrupted one are identical (difference 0.0), not merely close:
  weights, Adam's moments and the position in the data were all restored.
* In a real run set `save_every=` (for example 500 steps), so a power cut costs at most that many steps.
* Delete the checkpoint, or pass `resume=false`, to start a new run with the same file name.
