# Glassbox

[![CI](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml)

**A transformer built from scratch in NumPy — every gradient hand-written and
verified, both GPT-2 and modern Llama-style architectures, and the internals
made visible.**

No PyTorch. No autograd. No `nn.Transformer`. The forward *and* backward passes
of attention, LayerNorm, RMSNorm, GELU, SwiGLU, RoPE, softmax, and cross-entropy
are all implemented by hand, gradient-checked against numerical gradients, and
the whole thing trains on a CPU, generates with a KV-cache, and learns to write
text.

The name is the point: the opposite of a black box. You can see — and I can
explain — every operation and every gradient inside.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-numpy%20only-brightgreen)
![Tests](https://img.shields.io/badge/tests-39%20passing-brightgreen)
![Gradients](https://img.shields.io/badge/gradients-checked%20to%201e--8-brightgreen)

---

## Why this exists

Anyone can `import torch` and call `.fit()`. That doesn't show whether you
understand what's happening inside. Glassbox proves the opposite: I implemented
the transformer from the math up — including the part autograd normally hides,
the backward pass — and I can prove it's correct.

The clearest demonstration: **it learns.** On a tiny Shakespeare snippet, in
~15 seconds on one CPU core, using only hand-written gradients and a hand-written
Adam optimizer:

```
BEFORE training:  'to be qwawfmwfn qnmsdfbgbbrdewwoldbwibntotahf '
AFTER  training:  'to be or not to be that is the question whethe'
loss: 3.576 -> 0.088
```

## Two architectures, one codebase

Glassbox can be either generation of transformer, toggled with one argument:

```python
GPT(..., arch="gpt2")    # LayerNorm, learned positional embeddings, GELU MLP
GPT(..., arch="llama")   # RMSNorm, RoPE, SwiGLU MLP, weight tying
```

Being able to build **both** and explain every difference is the point — it
shows I understand how transformers actually evolved, not one fixed recipe.
(A visible payoff: the Llama-style model consistently starts training at a
*lower* loss than GPT-2 style, a real effect of the better architecture.)

## Run it

```bash
python -m glassbox.gradcheck    # prove every hand-written gradient is correct
python -m glassbox.demo         # gradient-check + train + generate + visualize
python -m glassbox.web          # interactive dashboard (train/generate/attention)
python -m pytest tests/ -q      # the test suite (or: python tests/test_glassbox.py)
```

---

## The concepts, and where each lives

Each file is one idea.

### `tensor_ops.py` — the primitives, forward and backward
Every op stores what it needs on the forward pass and returns the gradient on
the backward pass. The backward functions are just the chain rule, by hand:
- **Matmul**: `dx = dy @ Wᵀ`, `dW = xᵀ @ dy`.
- **Softmax**: the compact form `dx = s * (dy - Σ(dy*s))`.
- **LayerNorm**: the three-term gradient from mean and variance both depending
  on every element — the fiddly one to derive on a whiteboard.
- **RMSNorm** (modern): Llama's normalization. Drops LayerNorm's mean-subtraction
  and bias, keeping only the re-scaling by root-mean-square — which turns out to
  be the part that matters. Fewer ops, fewer params.
- **CrossEntropy**: fused with softmax so the gradient collapses to the elegant
  `softmax(logits) - onehot(targets)`.
- **GELU**: the tanh-approximation activation.

### `rope.py` — Rotary Position Embeddings (modern)
The position scheme used by Llama, Mistral, GPT-NeoX. Instead of *adding* a
learned position vector, it *rotates* each query and key by an angle
proportional to its position. The payoff: when you take q·k in attention, the
result depends only on the *relative* distance between positions — the absolute
rotations cancel. So the model gets relative-position awareness for free and
extends past its trained length. Rotations are orthogonal, so the backward pass
just rotates the gradient the other way.

### `attention.py` — self-attention, the heart of it
`softmax(Q Kᵀ / √d) V`, with:
- **The √d scaling**: without it, dot products grow with dimension, saturate the
  softmax toward one-hot, and kill the gradient.
- **Causal masking**: future positions set to −∞ before softmax; the attention
  maps come out lower-triangular, a visual proof the mask works.
- **Multi-head**: several attention patterns in parallel.
- **KV-cache** (modern inference): during generation, cache each step's keys and
  values so each new token costs O(T) instead of recomputing O(T²). Verified to
  produce *bit-identical* output to the slow path, and bounded to a sliding
  window of the context size.

### `model.py` — assembling a GPT
Token (+ optional learned positional) embeddings → N pre-norm residual blocks →
final norm → projection to vocabulary. Highlights:
- **Residual connections**: why gradients survive many layers; in backward, a
  skip sends gradient to *both* branches.
- **Pre-norm**: norm inside the residual (what modern GPTs use, trains more
  stably than post-norm).
- **SwiGLU** (modern): Llama's gated feed-forward, `silu(xWg) * (xWu)` then down-
  project — a learned input-dependent gate, strictly more expressive than a
  fixed activation. Hidden width uses the 2/3 rule to keep params comparable.
- **Weight tying** (modern): reuse the token embedding as the output projection;
  fewer parameters and a known regularizer. The backward correctly sums the
  gradient from both the input lookup and the output projection.

### `optimizer.py` — Adam by hand
Momentum + per-parameter step scaling + bias correction. Shows the optimizer
isn't magic.

### `gradcheck.py` — the honesty capstone
Compares every hand-written gradient to a numerical one
(`(f(x+h) − f(x−h)) / 2h`). All primitives, RMSNorm, RoPE, SwiGLU, attention,
and **both full architectures end to end** pass to **1e-8 or better**. This is
how you defend "my backprop is correct" — not "trust me", but "here's the check."

### `interpret.py` — making the invisible visible
Renders each head's attention as an SVG heatmap (rows = query, columns = key,
darkness = weight) and gives a plain-language read of what each head does
("looks mostly at the previous token"). Turns an abstract matrix into something
you can point at and explain.

### `web.py` — an interactive dashboard
Pick an architecture, **train live** (loss streams in via Server-Sent Events),
**generate** with a temperature control (KV-cached), and **visualize attention**
inline. Standard-library HTTP server, no framework, responsive down to phone
widths.

---

## Honest limitations

- It's **tiny and educational**: character-level, small dimensions, trained on a
  little text. It demonstrates the mechanism, it is not a competitive LM.
- The head-behavior summaries in `interpret.py` are **heuristics** — a starting
  interpretation to verify, not a claim of what the head "really" computes.
- Generation past the trained context window clamps positions and slides the KV
  window, so quality degrades there (by design — the model never saw longer
  contexts). RoPE degrades more gracefully than learned positions, which is
  itself a reason it won.
- NumPy on CPU is slow; this is for understanding, not scale. See the Colab
  notebook for a larger run; a real large model would be a PyTorch port of the
  same architecture.

## What I'd add next

- Grouped-query attention (fewer KV heads than Q heads — Llama-2/3, Mistral).
- Dropout and a learning-rate warmup/decay schedule.
- A byte-pair tokenizer instead of char-level.
- Batched multi-head as a single tensor op (currently a readable per-head loop).
