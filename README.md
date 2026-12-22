# Glassbox

[![CI](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies: NumPy only](https://img.shields.io/badge/dependencies-numpy%20only-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devfrankduah/glassbox/blob/main/notebooks/train_glassbox_colab.ipynb)

A small transformer written from scratch in NumPy. Every backward pass is
written by hand and checked against a numerical gradient. The same code builds
a GPT-2 style model or a Llama style one, trains on a CPU, generates with a KV
cache, and draws each attention head as a heatmap.

There's no PyTorch and no autograd. Attention, LayerNorm, RMSNorm, GELU,
SwiGLU, RoPE, softmax and cross-entropy each get a forward and a backward you
can read in one sitting.

```text
$ python -m glassbox.demo
...
loss: 3.576 -> 0.085
BEFORE training: 'to be qwawfmwfn qnmsdfbgbbrdewwoldbwibntotahf '
AFTER  training: 'to be that is the question whether tis nobler '
```

That's a two-layer model learning a short Shakespeare passage in about five
seconds on one laptop CPU core, with nothing but the hand-written gradients and
a hand-written Adam.

## Quick start

```bash
git clone https://github.com/devfrankduah/glassbox.git
cd glassbox
pip install numpy pytest

python -m glassbox.demo         # gradient check, train, generate, write attention SVGs
python -m glassbox.gradcheck    # each primitive's backward against a numerical gradient
python -m glassbox.web          # local dashboard at http://localhost:8000
python -m pytest tests/ -q      # the full test suite
```

Run everything from the repo root. There's nothing to build. The demo writes
its heatmaps to `glassbox_out/`.

## Use it as a library

```python
from glassbox import GPT, CharDataset, train, generate

text = open("input.txt").read()
ds = CharDataset(text, block_size=32)
model = GPT(vocab_size=ds.vocab_size, d_model=64, n_heads=4, n_layers=2,
            block_size=32, arch="llama")
train(model, ds, steps=300)
# The vocabulary is the set of characters in the text, so the prompt must
# use only those characters.
print(generate(model, ds, text[:8], 200))
```

`arch` picks one of two presets:

|                   | `arch="gpt2"`      | `arch="llama"`              |
| ----------------- | ------------------ | --------------------------- |
| Normalization     | LayerNorm          | RMSNorm                     |
| Positions         | learned embeddings | rotary (RoPE)               |
| Feed-forward      | GELU MLP           | SwiGLU                      |
| Output projection | its own matrix     | tied to the token embedding |

Each piece can also be set on its own (`norm`, `ff`, `use_rope`,
`tie_weights`). Pass `n_kv_heads` smaller than `n_heads` for grouped-query
attention, where several query heads share one key and value head.
`generate_cached` keeps a KV cache and, within the context window, produces
the same text as `generate` for the same seed.

`BPEDataset(text, block_size, vocab_size=512)` has the same interface as
`CharDataset` but uses byte-level BPE tokens, so any text and any prompt
encode. Pass `tokenizer=` to encode a held-out split with the training
split's vocabulary.

`residual_stream(model, idx)` returns the residual stream after the
embeddings and after each block. `fit_linear_probe(features, labels)` fits
logistic regression to it, and `probe_predict` scores new data.

## How the gradients are checked

Each op saves what it needs on the forward pass and returns the input gradient
on the backward pass. To test one, `gradcheck.py` moves every input up and down
by `h = 1e-5`, takes the central difference of the loss, and compares that
with the hand-written gradient. A check passes when the relative error is
below 1e-4.

- `python -m glassbox.gradcheck` covers the primitives: matmul (input and
  weight), softmax, LayerNorm (input, gain and bias), GELU, and the fused
  softmax cross-entropy. Their relative errors fall between 8e-11 and 1.5e-8.
- The test suite adds RMSNorm, RoPE, SwiGLU, single-head attention,
  grouped-query attention, and both full models end to end. The largest error
  there is about 8e-7, on the full Llama-style model.

## What's inside

Each file holds one idea.

| File            | What it does                                                                     |
| --------------- | -------------------------------------------------------------------------------- |
| `tensor_ops.py` | matmul, bias, softmax, LayerNorm, RMSNorm, GELU and cross-entropy, with backward |
| `rope.py`       | rotary position embeddings                                                       |
| `attention.py`  | causal self-attention, multi-head and grouped-query attention, the KV cache      |
| `model.py`      | pre-norm residual blocks, GELU and SwiGLU feed-forwards, weight tying, `GPT`     |
| `optimizer.py`  | Adam with bias correction                                                        |
| `data.py`       | character and BPE datasets, training loop, sampling with and without the cache   |
| `bpe.py`        | byte-level BPE tokenizer, vendored from cleave (the source commit is in the file) |
| `gradcheck.py`  | numerical gradients and the relative-error check                                 |
| `interpret.py`  | attention heatmaps as SVG, a plain-language read of each head, the residual stream and linear probes |
| `web.py`        | the dashboard: train with live loss over Server-Sent Events, generate, inspect   |
| `demo.py`       | the whole pipeline in one run                                                    |

## Derivations worth reading

The backward passes are the chain rule written out. A few are worth a look:

- **Matmul**: `dx = dy @ W.T` and `dW = x.T @ dy`.
- **Softmax**: the compact form `dx = s * (dy - sum(dy * s))`.
- **LayerNorm**: three terms, because the mean and the variance both depend on
  every element. It's the fiddly one to derive by hand.
- **Cross-entropy**: fused with softmax, so the gradient collapses to
  `softmax(logits) - onehot(targets)`.
- **Attention**: scores are divided by the square root of the head size. Without
  that, dot products grow with dimension, the softmax saturates toward one-hot,
  and the gradient vanishes. The causal mask sets future positions to negative
  infinity before the softmax, so the attention maps come out lower-triangular.
- **RoPE**: rotates each query and key by an angle proportional to its
  position, so a query-key dot product depends only on the distance between
  them. Rotations are orthogonal, so the backward rotates the gradient back.
- **Residual connections**: in the backward, the skip sends the gradient down
  both branches. That's why gradients survive many layers.
- **Weight tying**: the token embedding doubles as the output projection, so
  its gradient is the sum of the input-lookup gradient and the output gradient.
- **KV cache**: each new token attends over cached keys and values, costing
  O(T) per step instead of recomputing O(T^2). The cache is a sliding window
  bounded by the context size. With grouped-query attention it stores only the
  KV heads, so it's `n_heads / n_kv_heads` times smaller; see
  [docs/concepts/kv-cache.md](docs/concepts/kv-cache.md).

In the dashboard, the Llama preset starts training at a loss near ln(vocab),
the score of a uniform guess, while the GPT-2 preset usually starts higher.
Over model seeds 0 to 9, the Llama start stays within 0.06 of ln(vocab) every
time, and the GPT-2 start is higher in 9 of the 10 (seed 4 is the exception).
The difference comes from initialization. The tied output projection reuses
token embeddings drawn at scale 0.02, so the first logits sit near zero. The
GPT-2 head starts at scale 1/sqrt(d_model).

## Characters or BPE tokens?

`experiments/char_vs_bpe.py` trains the same model (2 layers, `d_model` 64,
4 heads) on the first 90% of Tiny Shakespeare, about 1M characters, once on
characters and once on BPE tokens with a 512-token vocabulary learned from
that 90% only. Steps (2,000), batch size, learning rate and seed are the same.
Both are scored on the last 10% in bits per character: total held-out
cross-entropy in bits over the characters it covers. Loss per token can't be
compared, since a BPE token covers about 1.9 characters here. Three seeds
each:

| Tokens | Steps | Block, in tokens | Context, about | Text read in training, about | Parameters | Held-out bits per char (mean) | Range over seeds |
| ------ | ----: | ---------------: | -------------: | ---------------------------: | ---------: | ----------------------------: | ---------------: |
| characters | 2,000 | 64 | 64 chars | 2.0M chars | 112,000 | 2.695 | 2.669 to 2.716 |
| BPE | 2,000 | 32 | 63 chars | 2.0M chars | 167,168 | 2.541 | 2.539 to 2.545 |
| BPE | 2,000 | 64 | 126 chars | 4.0M chars | 169,216 | 2.468 | 2.464 to 2.472 |
| characters | 3,932 | 64 | 64 chars | 4.0M chars | 112,000 | 2.560 | 2.535 to 2.575 |

At the same block and steps, BPE gets about twice the context and reads about
twice the text, so the second and fourth rows control for that. Matched on
both context and text read (first two rows), BPE is 0.15 bits per character
better. Matched on text read, with its longer context left in (last two
rows), it's 0.09 better. The seed ranges don't overlap in either pair.

What this doesn't settle: the BPE models have about 55,000 more parameters,
all in the embedding and output layers. It's also one corpus, one small
model and short training. Around 2.5 bits per character is far from what a
well-trained model reaches, and the gap could change with longer training.
The script downloads Tiny Shakespeare (1.1 MB) once, checks its SHA-256, and
takes about 12 minutes on two CPU threads.

## Limitations

- It's a teaching model: small, character-level by default, trained on a
  little text. It isn't a competitive language model.
- The head descriptions from `interpret.py` are heuristics, a starting point to
  check rather than a claim about what a head computes.
- Past the trained context length, generation clamps positions and slides the
  KV window, so quality drops. RoPE degrades more gently than learned
  positions.
- NumPy on a CPU is slow. The Colab notebook trains a larger config; anything
  bigger belongs in a framework.

## What I'd add next

- Dropout and a learning-rate warmup and decay schedule.
- Multi-head attention as one batched tensor op. It's a per-head loop today,
  for readability; grouped-query attention already batches.

## License

MIT. See [LICENSE](LICENSE).
