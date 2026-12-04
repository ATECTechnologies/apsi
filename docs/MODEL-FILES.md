# Model files

Apsi saves and loads models in the formats the rest of the ecosystem uses, and in its own checkpoint format
(`.apsim`) for everything those formats cannot hold: physical units, compressed tensors, the shape of the
parameter tree, integrity checks and signatures.

| Format | Save | Load | Inspect | Opens in |
|---|---|---|---|---|
| **Apsi checkpoint** `.apsim` | `save_model` | `load_model` | `model_info` | Apsi; any safetensors reader (PyTorch, JAX, Hugging Face) |
| **GGUF** `.gguf` | `save_gguf` | `load_gguf` | `gguf_info` | llama.cpp, Ollama, LM Studio, any GGUF reader |
| **safetensors** | `save_safetensors` | `load_safetensors` | `safetensors_info` | PyTorch, JAX, Hugging Face |
| ONNX / PyTorch | — | `onnx_model`, `torch_load` | — | see [`AI.md`](AI.md) |
| **Sealed package** `.apsipkg` | `pack_model` | `load_package` | `package_info` | Apsi; a library of its own (`apsi package lib`) |

All of them are in `use models`. Saving needs `--allow-write`, loading needs `--allow-read` (or the `fs`
permission), exactly like other file functions, and `apsi audit` reports their use.

## 1. Apsi checkpoints (`.apsim`)

```apsi
use models
use precision

let params = record(layers=[record(W=randn(4096, 4096), b=zeros(4096))],
                    mass=tensor([1.0, 2.0]) * 1kg)                 # units are kept
let small = quantize_model(params, int8)                            # compressed tensors are kept as they are

save_model("run/model.apsim", small, metadata=record(arch="mlp", step=12000))
let back = load_model("run/model.apsim")                            # memory-mapped: opens instantly
print(model_info("run/model.apsim"))
```

What the format guarantees:

- **Standard container.** Each `.apsim` file is a valid safetensors file. Any safetensors reader gets the tensors
  (compressed tensors appear as their codes plus a `NAME__qscale` tensor).
- **Exact round trip.** Records and lists come back as they were. Tensors keep their dtype and bits, `Quantity`
  values keep their unit, and QTensors (INT8, INT4, FP8, FP6, FP4, BF16) keep their codes, scales and format.
- **Integrity.** Each file stores a SHA-256 of its tensor table (names, dtypes, shapes, offsets) and its data.
  `load_model` checks it by default and refuses a damaged or modified file. Use `verify=false` to skip the check
  on trusted storage when load time matters.
- **Signatures.** `sign=true` signs with your per-user key (the same key that protects Apsi's caches), and
  `sign="shared secret"` signs with a key shared by a team. `load_model(path, key=true)` or
  `load_model(path, key="shared secret")` then refuses a file that is unsigned, was signed with another key, or
  was changed after signing. Signing uses HMAC-SHA256 over every shard digest and the Apsi metadata. Giving a key
  always turns verification on.
- **Large models.** A checkpoint larger than `shard` (default `"4GB"`) is split into
  `NAME-00001-of-0000N.apsim` files plus `NAME.apsim.index.json` in the Hugging Face layout. Load the index
  file. Each shard digest is recorded in the index, so mixing shards from different checkpoints is detected.
- **Safe parsing.** Loading never runs code from the file. Header size, every tensor offset and every
  size are checked against the file before anything is mapped. A malformed file gives a clear error, never a
  crash; this is covered by fuzz tests.
- **Atomic writes.** Files are written to a temporary name and renamed, so an interrupted save never leaves a
  half-written checkpoint under the real name.

### Layout

```
u64 little-endian   header length N
N bytes             JSON header (safetensors): tensor table + "__metadata__"
data                tensors, back to back, in table order
```

`__metadata__` keys written by Apsi (all values are strings, as safetensors requires):

| Key | Content |
|---|---|
| `format` | `"apsi-model"` |
| `version` | format version, currently `"1"` |
| `apsi` | Apsi version that wrote the file |
| `units` | JSON: tensor name → dimension vector |
| `qtensors` | JSON: tensor name → format, logical shape, axis, packing, scale shape, unit |
| `metadata` | JSON: your `metadata=` record |
| `sha256` | SHA-256 of the canonical tensor table followed by the data |
| `shard` | `"i/N"` in sharded checkpoints |

Tensor names are the parameter paths joined with dots (`layers.0.W`), so the tree is rebuilt from the names.

### Everything to resume training, in one file

```apsi
use models
save_checkpoint("run/step-12000", params, opt=opt, step=12000, config=record(d_model=512, layers=8),
                files={"tokenizer.json": "tok/tokenizer.json", "notes": "after warm-up"})
let ck = load_checkpoint("run/step-12000")       # record(params, optimizer, step, config, files, metadata)
var opt2 = ck.optimizer                          # Adam / AdamW / SGD with their moments and step count
```

`save_checkpoint` keeps the weights, the optimizer state, the step, a config record and any files (bytes, text or
a path) in one `.apsim` file; above `shard` (default 4 GB) it writes shards and an index instead. `load_checkpoint`
takes the file, the index, the name without extension or any one shard's name, and also reads files written by
`save_model` (then only `params` is set). Resuming continues exactly: the next optimizer step is bit for bit the one
the original would have taken.

### Another program's names, one file

A model ported from another framework can keep that framework's file layout, so either program reads the other's
checkpoints. `models.named_tensors(params, rows, shapes)` gives the parameter tree under the other program's names;
each row `[name, path, index, transpose, start, end]` says that tensor `name` (its rows `start:end`, `end` -1 = all)
is the leaf at `path` (`"encoder.layers.0.q.W"`; entry `index` of its first axis when `index >= 0`), transposed when
`transpose` is true (PyTorch keeps a Linear weight as `[out, in]`). Several rows may fill one tensor (a fused
`qkv` weight); `shapes` gives a tensor its own shape (a scalar for a `[1]` leaf).
`models.from_named_tensors(like, models.load_named_tensors(path), rows)` reads it back and names any tensor that is
missing or has the wrong shape. Text such as a tokenizer or a configuration goes in the file's metadata
(`save_safetensors(path, tensors, metadata)`, `models.safetensors_metadata(path)`).

Layers with running statistics besides their weights (`stateful = True`, with `state_get` / `state_set`) are listed
by `model_state(model)` and restored by `set_model_state(model, states)`; `fit_batches` checkpoints save and resume
that state with the weights.

## 2. GGUF

```apsi
use models
save_gguf("model.gguf", params, metadata=record(llama_context_length=4096), dtype="q8_0")
let m = load_gguf("model.gguf")          # record(params=…, metadata=…)
print(gguf_info("model.gguf"))
```

- GGUF version 3 with 32-byte alignment. Metadata of every GGUF type is supported (integers, floats, booleans,
  strings and arrays).
- `dtype` is `"f32"`, `"f16"` (default), `"bf16"`, `"q8_0"` or `"q4_0"`. Q8_0 and Q4_0 are the block formats of
  ggml and are **bit-identical** to the reference implementation (tested against the official `gguf` package).
  Tensors that cannot be block-quantized (1-D tensors, or rows that are not a multiple of 32) are written as F16
  or F32. Integer tensors keep their integer type.
- Loading memory-maps F32, F16, F64 and integer tensors and decodes BF16, Q8_0 and Q4_0 to f32.
- Units are stored as `apsi.units.<tensor>` keys, so Apsi gets them back and other readers ignore them.
- Name the keys the way your runtime expects (for example `general.architecture`, `llama.block_count`).
  `save_gguf(..., architecture="llama")` sets `general.architecture`.

## 3. Command line

```
apsi model info model.gguf                          # tensors, types, metadata (headers only)
apsi model info model.apsim.index.json
apsi model verify model.apsim                       # check SHA-256 of every shard
apsi model verify model.apsim --key "team secret"   # and the signature
apsi model convert model.safetensors model.gguf --dtype q4_0
apsi model convert model.gguf model.apsim --shard 2GB --key "team secret"
apsi model convert model.apsim model.safetensors
```

`convert` reads `.safetensors`, `.gguf` and `.apsim` (including sharded ones) and writes any of the three.
Compressed tensors are expanded to f32 when the target format cannot hold them.

## 4. Sealed packages: a trained model to give away, without your code

A package is one file with the model's architecture and its weights, encrypted: ChaCha20 (RFC 8439) with a
256-bit key and HMAC-SHA256 over everything (encrypt-then-MAC). Without the key nothing in it can be read — not
the weights, not even which layers the model has — and a changed byte is refused before anything is decoded. The
architecture is stored as data (each layer's kind and the settings it was made with), so opening a package never
runs code from the file, and the program that trained the model is not needed.

```apsi
use layers
let p = fit(model, model.init(), X, y, loss="cross_entropy", epochs=10).params
pack_model("classifier.apsipkg", model, p, password="a long passphrase",
           metadata=record(classes=["cat", "dog"]), public=record(name="classifier", version="1.0"))

let m = load_package("classifier.apsipkg", password="a long passphrase")
print(m.predict(X_new), m.metadata.classes)
print(package_info("classifier.apsipkg"))      # what anyone can read: the cipher and the public fields
```

`password=` derives the key with scrypt (2^15 × 8: slow to guess on purpose); `key=new_key()` uses 32 random
bytes instead (keep the hex string safe: it opens the package). Only Apsi's own layers can be packaged; a layer
written in your program is refused with a clear message.

**A library for the people who run the model:**

```bash
apsi package lib classifier.apsipkg classifier --out dist     # dist/classifier/ + dist/pyproject.toml
pip install dist                                               # or copy dist/classifier next to the program
```

```python
import classifier
classifier.load(password="a long passphrase")      # or key=...
print(classifier.predict(x))
```

The library holds the package and the functions `load`, `predict`, `info` and `as_torch` (the model as a PyTorch
module for inference, when PyTorch is installed). It needs only Apsi installed, never your training program or its
folder. The key stays with whoever may run the model. `--embed-key KEY` puts the key inside the library so it runs
without one: convenient for your own deployments, but anyone who has the library can then run the model.

**Opening packages from others is safe.** A package can only make Apsi's own layers. A package that names anything
else, such as a process, a function, or a class imported into an Apsi module, is refused before anything is made,
even if it was sealed with the right key.

**The publisher's signature.** The key that opens a package can also seal a changed one, so everyone you give the
key to could make a package that opens. A signature proves who made the file:

```apsi
let me = new_signing_key()                       # record(private=…, public=…): keep private to yourself
pack_model("model.apsipkg", model, p, key=k, sign=me.private, expires="2027-12-31")
print(package_info("model.apsipkg").signed)      # true: checked without the key that opens it
let m = load_package("model.apsipkg", key=k, signer=me.public)   # refused unless signed by you, unchanged
```

A library built from a signed package checks the signature every time it opens the package. After `expires=`, the
package is refused.

**A watermark per copy.** Encryption protects the file, not the weights while the model runs: whoever runs it on
their own machine has the decrypted weights in memory. A watermark does not stop that copy, but it makes the copy
traceable:

```apsi
let copy = watermark(p, owner_key, "customer-0042")             # weights move by 0.2 % of their spread
pack_model("for-0042.apsipkg", model, copy, key=k, sign=me.private)
# later, on weights found somewhere:
let r = watermark_check(found, owner_key, customers, reference=p)
print(r.found, r.scores[r.found])                # "customer-0042", z far above 6
```

Each copy carries a different mark. The mark survives fine-tuning and added noise, and the check never names a mark
the weights do not carry (false matches: about one in a billion at the threshold of 6). With `reference=` (your
unmarked weights) the check works for a model of any size. Without it, the model needs about 10 M weights at the
default strength. Measure the effect on your model's answers before you ship. A mark does not survive retraining
from scratch, or a change to the shape of the weights (pruning whole rows, distillation into another model).

## 5. Choosing a format

| Need | Use |
|---|---|
| Resume training, keep units, compressed weights and the tree; detect tampering | `.apsim` |
| Run the model in llama.cpp, Ollama or LM Studio | GGUF |
| Hand weights to PyTorch, JAX or the Hugging Face Hub | safetensors, or `.apsim` (it is safetensors) |
| Checkpoints of 70B–2T parameters | `.apsim` with sharding (and `apsi plan` for the hardware) |

## Worked example: ship a trained model and know it arrived intact

Train, save with the information a user of the model needs, read that information without loading the weights,
load it, and see a damaged copy refused.

```apsi
# ship a trained model: save it with what it needs to be used, read that back, load it, refuse a changed copy
use nn
use models

let X, y = make_moons(400, noise=0.15, seed=1)
fn forward(p, x) = relu(x @ p[0].W + p[0].b) @ p[1].W + p[1].b
fn loss(p, x, labels) = cross_entropy(forward(p, x), labels)
let p = train(loss, mlp_init([2, 32, 2], seed=0), (X, y), adam(lr=0.02), epochs=40, batch_size=32, verbose=false).params

save_model("moons.apsim", p, metadata=record(arch="mlp 2-32-2", classes=["inner", "outer"]))
let info = model_info("moons.apsim")
print(info.metadata.classes, info.tensors, "tensors,", info.bytes, "bytes")

let back = load_model("moons.apsim")
print("same predictions:", max(abs(forward(back, X) - forward(p, X))) == 0.0)

try:
    load_model("moons_bad.apsim")                         # a copy with one byte changed
except Exception as e:
    print("refused:", e)
```

```bash
apsi run ship.apsi --allow-read --allow-write
```

```text
["inner", "outer"] 4 tensors, 1296 bytes
same predictions: true
refused: moons_bad.apsim is damaged or was modified: its data does not match the SHA-256 stored in the file
```

* `metadata=` travels inside the file: class names, the architecture, the data version, anything a user of the
  model must know. `model_info` reads it from the header only, so it is instant even for a 30 GB model.
* The predictions after loading are identical, not close: the tensors are stored with their exact dtype and bits.
* The SHA-256 covers the tensor table and the data. A truncated download, a disk error or an edit is refused
  instead of giving wrong answers later. To prove who made a file as well, save with `sign=true` and load with
  the same key.
* The file is also a valid `.safetensors` file, so PyTorch, JAX or Hugging Face tools open the tensors directly.
