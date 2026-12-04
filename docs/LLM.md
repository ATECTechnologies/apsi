# Your own language model: `use llm`

`use llm` builds, trains, tunes and talks to a language model in a few lines. It is written in Apsi and is the same
file for `apsi run` and for native programs (`apsi build --native`), where it trains several times faster.

```apsi
use llm
let m = llm.create(data={"faq.jsonl": 3, "notes/": 1}, layers=4, d=256, heads=8, kv_heads=2, experts=4)
m.train(steps=2000)
print(m.chat("What is Apsi?"))
m.save("my_model")
let again = llm.load("my_model")
```

## Data

- `data=` a file, a folder, a glob (`"notes/**/*.txt"`), a list of strings or of `[question, answer]` pairs, or
  `{source: weight}`: a weight is how often a source's records are drawn (data importance; 0 keeps a source out of
  training but its characters in the tokenizer).
- `.txt` / `.md` files are text; `.jsonl` / `.json` rows can be `{"text": …}`, `{"question": …, "answer": …}`,
  `{"prompt": …, "response": …}`, `{"instruction": …, "output": …}` or `{"messages": [{"role": …, "content": …}]}`.
- Question / answer and chat data learn only the answers (the loss is masked on the questions), and training
  windows start at the start of a record, so the model learns to answer rather than to continue the question.
- `m.add_data(source, weight)` adds more later.

## The model

`llm.create(...)` takes `tokenizer` (`"bpe"` with `vocab`, `"chars"`, `"bytes"`), `layers`, `d`, `heads`,
`kv_heads` (grouped-query attention), `ff`, `context`, `experts` / `top_k` / `moe_every` (mixture of experts),
`dropout`, `tie` (tied output embedding), `seed`, `system` (a default system prompt) and any `llm.config` field
(`rope_base`, `aux_weight`, `z_weight`, `dtype`, …).

Inside: token embedding, RMSNorm, rotary positions, grouped-query attention with a key / value cache, SwiGLU
feed-forward, a mixture of experts with top-k routing, sparse dispatch, the load-balancing loss and the router
z-loss. `print(m)` shows the parameters, and how many of them one token uses.

## Training

`m.train(steps, batch, lr, warmup, accumulate, clip, weight_decay, eval_every, val_fraction, log_every, seed,
label_smoothing, checkpoint)`: AdamW with decoupled weight decay on matrices, warm-up then cosine learning rate,
global gradient clipping, gradient accumulation, validation loss and perplexity (with 20 records or more),
checkpoints. `log_every=0` prints only the last step, `verbose=false` nothing. It returns `loss`, `steps`,
`seconds` (and `val_loss`, `perplexity`).

`m.finetune(data, steps, rank, alpha, lr, targets, replay)`: low-rank adaptation (LoRA). The weights stay frozen;
`A @ B` of rank `rank` is learned for the chosen matrices (`wq wk wv wo w1 w3 w2`), a small share of the
parameters. `replay` (0.3) mixes in what the model learned before so new data does not overwrite it. `merge=true`
folds the adapters into the weights, so the tuned model runs as fast as before.

`m.loss(text)`, `m.loss(question, answer)` and `m.perplexity(text)` measure it.

**Where it trains and in what number format.** `llm.create(…, device="auto", precision="auto")`, and the same two
parameters on `m.train` and `m.finetune`, take the values every module takes: `device="cpu"`, `"gpu"` or `"auto"`
(the GPU when there is one); `precision="fp32"`, `"bf16"`, `"fp16"`, `"fp8"` or `"fp64"` for training (`"auto"`:
bf16 on a GPU, fp32 on the processor). With nothing given, `APSI_DEVICE` / `APSI_PRECISION` or `apsi.toml`
(`[run] device = "cpu"`) decide. `m.device` and `m.precision` say what was used, the first line of the training log
says it too, with the processor's threads, vector unit, GFLOP/s reached and the share of the processor's peak, and
`m.save` keeps the precision. A low-bit format (`"int8"`, `"int4"`, `"fp6"`, `"fp4"`) is for finished weights:
training with it is an error that names the formats that train. With `device="gpu"` the weights, the gradients and
the optimizer stay on the card for the whole training (in float32 storage; bf16 / fp16 / fp8 are rounded to after
every step), and come back to the processor when it ends, so `m.save`, `m.generate` and `m.chat` work as before.

```apsi
use llm
let m = llm.create(["hello world, hello apsi"] * 8, tokenizer="chars", d=32, layers=1, heads=2, context=16,
                   device="cpu", precision="bf16")
m.train(steps=2, batch=2, log_every=1)
print(m.device, m.precision)       # cpu bf16
```

## Talking to it

- `m.chat(message, history, system)`: the most likely answer (greedy); give `temperature`, `top_k`, `top_p` and
  `repetition_penalty` for varied replies. History that does not fit the context loses its oldest turns first;
  the system prompt and the new message always stay, and no turn is cut in half.
- `m.conversation(system, keep_first)`: a chat that remembers. Every turn's keys and values stay cached, so a new
  message costs only its own tokens, not the whole history again (`c.tokens_processed()`). When the context fills
  up the oldest turns leave (the system prompt and the first `keep_first` exchanges are pinned) and the cache is
  rebuilt once.
- `m.generate(prompt, max_new, temperature, …)` continues a text.
- `m.extend_context(factor)` reads longer texts (position interpolation of the rotary angles); a short `train()` at
  the new length makes it fluent there.

## Your own parts

Everything is a plain Apsi function you can copy and change: `llm.forward`, `llm.attention`, `llm.moe`,
`llm.swiglu`, `llm.rms_norm`, `llm.rope_tables`, `llm.token_loss`, `llm.init_params`. A model of your own trains
and talks with the same machinery:

```apsi
fn my_init(cfg, seed) = record(w=tensor(zeros(cfg.vocab, cfg.vocab), "float32"))
fn my_forward(cfg, p, ids, caches, offset, train, seed) = p.w[ids]      # logits, or [logits, aux, z]
let b = llm.create(data="faq.jsonl", tokenizer="chars", init=my_init, forward=my_forward)
b.train(steps=200)
```

`llm.load(path, forward=my_forward)` loads one back.

## Worked example: a support bot from your own answers

A small model learns a handful of question / answer pairs, then learns one more answer later without being trained
again from the start. This exact program took 1 min 32 s with `apsi run` on a cloud Linux VM (Python 3.13,
no GPU); a real FAQ with hundreds of pairs wants more `layers`, a larger `d` and the `"bpe"` tokenizer.

```apsi
# a tiny support bot trained from question/answer pairs, then tuned with LoRA when a new answer is added
use llm

let faq = [
    ["How do I reset my password?", "Open Settings, then Security, then Reset password."],
    ["Where is my invoice?", "Invoices are under Billing, one per month."],
    ["How do I cancel?", "Open Billing and choose Cancel plan."],
    ["Do you have an API?", "Yes. Create a key under Settings, then Developer."]]

let m = llm.create(data=faq, tokenizer="chars", layers=2, d=96, heads=4, kv_heads=2, context=96, seed=1)
let r = m.train(steps=300, batch=16, lr=3e-3, log_every=0, verbose=false)
print(f"loss {r.loss:.3f} after {r.steps} steps")
print(m.chat("Where is my invoice?"))

# a new answer later: tune only small adapters, keep what it knew
m.finetune([["Is there a phone line?", "Yes, call support on weekdays."]], steps=400, rank=8, lr=3e-3, replay=0.3, merge=true, verbose=false)
print(m.chat("Is there a phone line?"))
print(m.chat("How do I cancel?"))
m.save("support_bot")                                   # llm.load("support_bot") later; needs --allow-write
```

```text
loss 0.026 after 300 steps
Invoices are under Billing, one per month.
Yes, call support on weekdays.
Open Billing and choose Cancel plan.
```

* Question / answer data trains only on the answers, so the model learns to reply, not to repeat the question.
* `finetune` learns small rank-8 adapters while the weights stay frozen; `replay=0.3` mixes in the old pairs so
  the new answer does not overwrite them (the last line still answers the old question correctly).
  `merge=true` folds the adapters back in, so the tuned model is as fast as before.
* A model this small memorises; it does not understand new questions. It is the right size for a fixed menu of
  answers, for tests and for learning how training behaves. For open questions use a pretrained model from
  [`use hub`](HUB.md) and tune that.
