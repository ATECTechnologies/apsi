# Building AI with Apsi

Apsi does not force a ready-made architecture on you. Every network is an ordinary function that takes a
"parameter tree" (record / list / struct), and `grad` differentiates with respect to every parameter in it.
Whatever architecture you invent, you can write it down directly.


## Start in a few lines

Ready-made models from Hugging Face, run by Apsi itself (no PyTorch, no transformers). Run with
`apsi run ai.apsi --allow-net=huggingface.co`:

```apsi
use hub

let sentiment = hub.pipeline("sentiment-analysis", "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(sentiment("Apsi is a joy to use"))          # {"label": "POSITIVE", "score": 0.99…}

let st = hub.model("sentence-transformers/all-MiniLM-L6-v2")
print(st.similarity("A cat sits on the mat", "A kitten is on the rug"))

let lm = hub.model("HuggingFaceTB/SmolLM2-135M")
print(lm.generate("The three laws of motion are", max_new_tokens=40))
```

Train your own network (no downloads, `apsi run 05_train.apsi`):

```apsi
# a small network learns XOR
use layers
use nn
let X = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
let Y = tensor([[0.0], [1.0], [1.0], [0.0]])
let model = layers.sequential([layers.dense(2, 16, act="tanh"), layers.dense(16, 1)])
let r = layers.fit(model, model.init(seed=0), X, Y, loss="mse", opt=adam(lr=0.02), epochs=800, batch_size=4, verbose=false)
print([round(float(v), 2) for v in layers.predict(model, r.params, X)[:, 0]])     # [0.0, 1.0, 1.0, 0.0]
```

Your own small language model from scratch — a tokenizer, a modern decoder, training and writing — is
[cookbook program 06](COOKBOOK.md); more of [`use hub`](HUB.md).


## Which tool for which job

| You want to … | Use | Page |
|---|---|---|
| call a ready-made model (classification, embeddings, text generation) | `use hub` | [Hugging Face models](HUB.md) |
| build a network of your own, from a few layers to a transformer | `use layers` | [Layers](LAYERS.md) |
| train it on your NVIDIA card with Apsi alone | `fit(..., backend="gpu")` | [Training on your GPU](GPU.md) |
| train for hours and survive any stop | `fit_batches(..., checkpoint=)` | [Training that finishes](TRAINING.md) |
| a language model of your own in a few lines | `use llm` | [Your own language model](LLM.md) |
| keep PyTorch code, or run on PyTorch | `apsi convert`, `backend="torch"` | [From Python and PyTorch](PYTHON.md), [Backends](BACKENDS.md) |
| learn a physical law from its equation | `use pinn` | [Physics-informed networks](PINN.md) |
| learn by trial and reward | `use rl` | [Reinforcement learning](RL.md) |
| save, share or protect a trained model | `save_model`, `pack_model` | [Model files](MODEL-FILES.md) |
| run a language model that is larger than the card | `gpu_weights=` | [Hugging Face models](HUB.md), [RAM, SSD and GPU](MEMORY.md) |
| plan the cards, memory and days a large training run needs | `apsi plan`, `use scale` | [Large models & clusters](SCALE.md) |
| send less to a hosted model | `use tokens` | [Fewer AI tokens](TOKENS.md) |
| serve a model to other programs | `hub.serve`, `use web` | [HTTP servers](SERVER.md) |


## 1. Build any architecture with `use layers`

Every layer is a pair of pure functions — `init(seed)` creates its parameters, `layer(params, x)` applies it — and
layers compose into graphs. Models are ordinary values: `grad`, optimizers, `save_params` and `fit` work on them.
This section is an overview; **[`LAYERS.md`](LAYERS.md) is the complete reference** (every layer with its shapes and
parameters, error messages, recipes).

```apsi
use layers
use nn

let model = sequential([linear(2, 64), activation("gelu"), dropout_layer(0.1), linear(64, 3)])
var params = model.init(seed=0)
let logits = model(params, X)                       # model(params, X, train=true) turns dropout on
let r = fit(model, params, X, y, loss="cross_entropy", opt=adam(lr=0.01), epochs=50, batch_size=64)
summary(model, r.params)                            # layer table with parameter counts
```

| Kind | Layers |
|---|---|
| dense | `linear(in, out)`, `dense(in, out, act)`, `bilinear`, `embedding(vocab, d)`, `positional_encoding(len, d, learned)` |
| convolution | `conv2d_layer(c_in, c_out, k, stride, padding="same")`, `max_pool(k)`, `avg_pool(k)`, `global_avg_pool()`, `flatten_layer()` |
| recurrent | `lstm_layer(in, hidden, return_sequences)`, `gru_layer(…)`, `last_step()` |
| attention | `multi_head_attention(d, heads, causal)` (self- or cross-attention), `transformer_block(d, heads, ff, causal)`, `transformer_encoder(d, heads, layers)` |
| **graph neural networks** | `gcn(in, out)`, `sage(in, out, aggregate)`, `gat(in, out, heads)`, `gin(in, out)`, `graph_pool("mean"\|"sum"\|"max")` + the graph `graph(edges=…, n=…, undirected, batch)` and the differentiable ops `segment_sum/mean/max/softmax`, `gather` |
| normalisation | `layer_norm_layer(d)`, `batch_norm_layer(d)`, `rms_norm_layer(d)`, `dropout_layer(p)`, `scale(d)` |
| activations | `activation("relu" \| "gelu" \| "silu" \| "swish" \| "mish" \| "elu" \| "leaky_relu" \| "tanh" \| "sigmoid" \| "softplus" \| "softmax")` or `activation(any_function)` |
| composition | `sequential([...])`, `residual(inner, pre_norm)`, `parallel(branches, combine="concat"\|"add"\|"mul"\|"mean"\|"list")`, **`dag(nodes, inputs, output)`** — any directed acyclic graph, several inputs and outputs, `add()`, `multiply()`, `concatenate()`, `lambda_layer(fn)`, `select(i)`, `identity()`, `reshape_layer(...)` |

**Any graph of layers** — each node is `[name, layer, input(s)]`:

```apsi
let net = dag([
    ["wide", linear(2, 3), "x"],
    ["deep", mlp([2, 32, 32, 3]), "x"],
    ["both", add(), ["wide", "deep"]],
], inputs=["x"], output="both")
```

**Graph neural networks** — pass the graph when applying or fitting; `mask` limits the loss to labelled nodes:

```apsi
let g = graph(edges=[[0, 1], [1, 2], [2, 0]], n=3, undirected=true)
let gnn = gat_net(8, 16, classes, heads=4)
let r = fit(gnn, gnn.init(seed=0), features, labels, loss="cross_entropy", graph=g, mask=train_mask, epochs=200)
```

**Model zoo** — `mlp(sizes)`, `resnet_mlp(in, out, width, blocks)`, `cnn(channels, classes, image)`,
`lstm_classifier(in, hidden, classes)`, `transformer_lm(vocab, d, heads, layers, context)` (GPT-style),
`transformer_classifier(vocab, classes, …)`, `autoencoder(in, latent)`, `vae(in, latent)` with `vae_loss`,
`gcn_net`, `gat_net`, `gin_net` (graph classification), `siamese(encoder, combine, head)`.

**Training** — `fit(model, params, X, y, loss="mse"|"cross_entropy"|"mae"|"bce"|"vae"|fn, opt, epochs, batch_size,
clip, schedule, graph, mask, val=(Xv, yv))` returns `record(params, history, val_history)`; `predict`, `summary`,
`count_params`. Full example: `examples/28_any_architecture.apsi`.

**On the GPU with Apsi alone** — `backend="gpu"` trains on an NVIDIA card with Apsi's own CUDA kernels (no PyTorch,
no CUDA toolkit, nothing to download; the driver is enough). Matrix products run on the tensor cores (bfloat16 with
float32 sums on Ampere and newer; three passes for `precision="fp32"`; a float32 kernel on older cards); parameters,
gradients and the AdamW state sit in three flat arrays updated by one kernel; the data set stays on the card and each
batch is gathered there, so the processor never makes the card wait inside an epoch. `backend="auto"` picks it when
there is a card and the model is made of the layers it has: linear, activations, dropout, layer_norm, rms_norm,
embedding, positional_encoding, residual, multi_head_attention, transformer_block (so `mlp`, `resnet_mlp`,
`transformer_lm`, `transformer_encoder`), with `cross_entropy` or `mse`, Adam / AdamW / SGD, `clip=`, `schedule=`,
`ema=` and `ewc=`. Several cards: `device="cuda:all"`. Measured with Apsi 2.6.6 on an RTX 3060 (`apsi gpu bench`, whole runs): a 10.9 M-parameter
GPT at 145,315 tokens/s and a 127 M one at 18,645 tokens/s, the card at 78 °C at most — details in [`GPU.md`](GPU.md).

```apsi
let r = fit(model, params, X, y, loss="cross_entropy", opt=adamw(lr=1e-3), epochs=3, batch_size=32,
            backend="gpu")                    # precision "auto" (bf16 tensor cores), "fp32", "fp8", "fp4", ...
print(r.device, r.gpu_memory_mb)              # gpu (NVIDIA GeForce RTX 3060, Apsi kernels, tensor cores)
```

**Low-bit training** — `precision="fp8" | "fp6" | "fp6_e2m3" | "fp4" | "int8" | "int4"` on every backend: the
weights are rounded to the format (one scale per 32 values, the layout the GPU runs models in) in each forward pass,
the gradient goes straight through to a float32 master copy. The model then runs in that format with exactly the
weights it learned. On cards with fp8 tensor cores (Ada, Hopper, Blackwell) `backend="torch"` with `"fp8"` also
multiplies in fp8 there.

**On GPUs with PyTorch** — the same model, trained by PyTorch on CUDA / ROCm / Apple MPS / Intel XPU with mixed
precision and `torch.compile`; the result is a normal Apsi parameter tree again (details: [`BACKENDS.md`](BACKENDS.md)):

```apsi
let r = fit(model, params, X, y, loss="cross_entropy", epochs=20, batch_size=256,
            backend="torch", device="cuda", compile=true)     # run with --allow-python
# precision="auto" (default): bf16 on cards that have it, fp16 on older ones, fp32 on the CPU; "fp32", "fp16",
# {"store": "float32", "compute": "bfloat16"} … to choose yourself
let m = torch_module(model, r.params)        # a real torch.nn.Module: state_dict, DDP, ONNX export
check_torch()                                # every layer compared with NumPy (outputs and gradients)
```

**Training text in any shape** — `data.text_dataset` reads `.txt .md .jsonl .json .csv .tsv .parquet` (a path,
a glob, a folder or a list) or records you already have, turns each record into text by its shape, tokenizes it with
any tokenizer and packs the tokens into training windows `(x, y)` (y is x moved by one):

```apsi
use data
let tok = hub.tokenizer("Qwen/Qwen2.5-0.5B-Instruct")         # or "bytes", "chars", a function, lm.tokenizer
let ds = data.text_dataset("corpus/*.jsonl", tokenizer=tok, seq_len=1024) |> shuffle(256) |> batch(8)
let qa = data.text_dataset("faq.csv", template="Q: {question}\nA: {answer}")   # your own layout
```

| record | read as |
|---|---|
| text, or `text` / `content` / `body` | the text |
| `messages` / `conversations` (`role`+`content` or ShareGPT `from`+`value`) | a conversation in the tokenizer's own chat format (ChatML, Llama 3, Gemma, Mistral) |
| `instruction` + `input` + `output` (Alpaca) | prompt and answer |
| `prompt` + `completion` / `response`, `question` + `answer` | prompt and answer |
| anything else | `template="…{field}…"`, `template=fn(record)` (text, or `[prompt, answer]`) or `field="name"` |

The prompt part of a conversation or an instruction is labelled -100 and `cross_entropy` leaves it out, so the model
learns the answers (`train_on_prompt=true` trains on everything). `pack=true` (default) joins records end to end, so
no window is padding; `pack=false` gives one window per record. `eos=` the id put after each record (found from the
tokenizer by itself; `eos=false` for none), `stride=` overlapping windows, `text_split="line"`/`"paragraph"` for
text files with one example per line or paragraph. `data.detect_format(record)` shows how a record will be read.

**Your own tokenizer** — `data.train_tokenizer("corpus/", vocab_size=32000)` trains a byte-level BPE tokenizer on
the same sources (`tok.save("tokenizer.json")`; `text_dataset(tokenizer=tok)`). **Long runs** —
`fit_batches(…, steps=, checkpoint=, save_every=)` resumes exactly after any stop. Both: [`TRAINING.md`](TRAINING.md).

## 2. Design your own, function by function

```apsi
use nn

# a home-made architecture: gated residual blocks
fn block(p, x):
    let gate = sigmoid(x @ p.g.W + p.g.b)
    let h = gelu(layer_norm(x) @ p.f.W + p.f.b)
    return x + gate * h

fn model(p, x):
    var h = x @ p.inp.W
    for layer in p.blocks:
        h = block(layer, h)
    return h @ p.out.W

let params = record(inp=dense(16, 64), blocks=[record(g=dense(64, 64), f=dense(64, 64)) for _ in 0..4],
                    out=dense(64, 1))
let loss, grads = value_and_grad(fn(p) => mse(model(p, X), y))(params)
```

Building blocks:

| Area | Available |
|---|---|
| Ops | `@`, `einsum`, conv2d, max-pool, attention, layer/batch/RMS norm, dropout, embeddings, causal mask, LSTM, GRU |
| Activations | relu, gelu, sigmoid, tanh, softplus, softmax, log-softmax — and any function you write |
| Losses | mse, cross-entropy, or your own (including physics losses that use higher-order autodiff) |
| Optimizers | SGD (momentum), Adam, AdamW, RMSprop, Adagrad, L-BFGS (`minimize`), gradient clipping, LR schedules |
| Training | the ready-made `train()` or your own loop (`value_and_grad` + `opt.step`) |
| Data | `use data` (streaming, parallel, prefetch, SSD cache) |
| Precision | f64/f32/f16/bf16/fp8/fp6/fp4/int8/int4, quantization-aware training (`round_to`) |

## 3. Use less RAM / VRAM

| Technique | How | Effect |
|---|---|---|
| Memory-mapped loading | `load_safetensors(path)` | any file size opens instantly; only the parts you use are read |
| Load in a small format | `load_safetensors(path, dtype=int8)` / `fp8_e4m3` / `int4` / `fp4_e2m1` | 4–8× smaller than f32 (16× smaller than f64) |
| Compress an existing model | `quantize_model(params, int8)`, then compute with `qlinear(x, W, b)` | example 26: 67.5 KB → 18.6 KB with the same accuracy (99.3 %) |
| Train to tolerate compression | `round_to(W, fp8_e4m3)` inside the forward pass | gradients pass through (straight-through estimator) |
| Data larger than RAM | `open_tensor` / `load_tensor(mmap=true)` + `from_tensors(batch=…)` | stream from SSD |

## 4. Use pretrained models from other ecosystems

Install the library with pip as usual and call it from Apsi (run with `--allow-python`):

```apsi
use models
let classify = hf_pipeline("sentiment-analysis")          # pip install transformers torch
print(classify("Apsi is great"))

let net = onnx_model("resnet50.onnx")                       # pip install onnxruntime(-gpu)
let logits = net(image_batch)                               # picks TensorRT / CUDA / DirectML / CPU for you

let weights = torch_load("checkpoint.pt")                   # pip install torch (safe weights_only mode)
let hf_weights = load_safetensors("model.safetensors", dtype=int8)   # no extra library needed
```

Existing PyTorch/numpy code can be translated with `apsi convert model.py`: `nn.Module` models, losses,
optimizers, data loaders and training loops become native Apsi that runs without Python or PyTorch, with the same
outputs and gradients as PyTorch for the same weights. `load_torch_weights(model, params, state_dict)` imports
pretrained weights (see [`PYTHON.md`](PYTHON.md#--idiomatic-pytorch-programs--native-apsi-no-python-no-pytorch)).
Any other Python library: `pyimport("module")`, then `to_torch` / `from_torch` to move tensors back and forth
(after `use layers`, `torch_module(model, params)` turns a whole Apsi model into a `torch.nn.Module`).
`apsi pkg install ai` installs ONNX Runtime, PyTorch and Transformers into Apsi's own runtime.

## 5. Serve it as an API

A language model behind the OpenAI API: `apsi serve-model Qwen/Qwen2.5-3B-Instruct` or `hub.serve(lm, port=8000)`
(streaming, a fair queue, API keys, `/metrics`; [`HUB.md`](HUB.md#serving-a-model-the-openai-api)). Your own model
or your own routes with `use web`:

```apsi
use web
let app = server()
@app.post("/predict")
fn predict(req) = {"y": model(params, tensor(req.json()["x"]))}
app.run(port=8080)
```

Complete examples: `examples/23_web_api.apsi`, `26_model_serving.apsi` and `27_pretrained_models.apsi`.
Server security is covered in [`SERVER.md`](SERVER.md).

## 6. Save and share models

`save_model` writes an Apsi checkpoint (`.apsim`): a standard safetensors file that also keeps units, compressed
tensors and the parameter tree, checks a SHA-256 when loading, can be signed, and splits huge models into shards.
`save_gguf` writes GGUF for llama.cpp, Ollama and LM Studio, with Q8_0 and Q4_0 bit-identical to ggml.
`apsi model convert` converts between safetensors, GGUF and `.apsim`. Full reference:
[`MODEL-FILES.md`](MODEL-FILES.md).

```apsi
use models
save_model("ckpt/model.apsim", params, metadata=record(step=step), sign=true)
let params = load_model("ckpt/model.apsim", key=true)
save_gguf("model-q8.gguf", params, dtype="q8_0")
```

## Model file safety

- `load_safetensors` never runs code from the file (unlike pickle) and checks that every offset stays inside the file
- `load_model` and `load_gguf` check every header size and offset against the file before mapping it, and
  `load_model` checks the SHA-256 (and the signature when you give a key)
- `torch_load` uses `weights_only=True`, so code embedded in a `.pt` file is not executed
- the on-disk cache is signed with HMAC
