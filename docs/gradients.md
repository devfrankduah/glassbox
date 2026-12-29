# The gradients

## How they're checked

Each op saves what it needs on the forward pass and returns the input gradient
on the backward pass. To test one, `gradcheck.py` moves every input up and down
by `h = 1e-5`, takes the central difference of the loss, and compares that
with the hand-written gradient. A check passes when the relative error is
below 1e-4. The checks run in float64, and training in float32.

- `python -m glassbox.gradcheck` covers the primitives: matmul (input and
  weight), softmax, LayerNorm (input, gain and bias), GELU, and the fused
  softmax cross-entropy. Their relative errors fall between 8e-11 and 1.4e-8.
- The test suite adds input gradients for RMSNorm, RoPE, SwiGLU, multi-head
  attention and grouped-query attention, plus RMSNorm's gain and grouped-query
  attention's four weights. Then it checks both full models end to end, on
  every weight the optimizer updates: 35 arrays in the GPT-2-style model and
  26 in the Llama-style one. That covers the embeddings, each norm's gain (and
  bias, in GPT-2), each head's query, key and value weights, the attention
  output projection and the feed-forward weights. The largest error is about
  1.5e-5, on the gate weight of the Llama-style model's second SwiGLU layer.
- A numerical gradient only shows that the backward fits the forward. So
  `tests/against_pytorch.py` also compares both with Hugging Face's GPT-2 and Llama on PyTorch:
  what every layer passes on, every weight's gradient and the KV cache, on small random
  models. CI runs it. [gpt2.md](gpt2.md) has the results.

## Derivations worth reading

The backward passes are the chain rule written out. A few are worth a look:

- **Matmul**: `dx = dy @ W.T` and `dW = x.T @ dy`.
- **Softmax**: the compact form `dx = s * (dy - sum(dy * s))`.
- **LayerNorm**: three terms, because the mean and the variance both depend on
  every element. It's the fiddly one to derive by hand.
- **Cross-entropy**: fused with softmax, so the gradient collapses to
  `(softmax(logits) - onehot(targets)) / N` for the mean over N positions.
- **Attention**: scores are divided by the square root of the head size. Without
  that, dot products grow with dimension, the softmax saturates toward one-hot,
  and the gradient vanishes. The causal mask sets the scores of future positions
  to -1e9 before the softmax, which rounds their weights to exactly 0, so the
  attention maps come out lower-triangular.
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
  [docs/concepts/kv-cache.md](concepts/kv-cache.md).

## Why the two presets start at different losses

In the dashboard, the Llama preset starts training at a loss near ln(vocab),
the score of a uniform guess, while the GPT-2 preset usually starts higher.
Over model seeds 0 to 9 (2 layers, `d_model` 64, 4 heads), the Llama start stays
within 0.06 of ln(vocab) every time, and the GPT-2 start is above the Llama start in 9 of the 10 (seed 4 is
the exception).
The difference comes from initialization. The tied output projection reuses
token embeddings drawn at scale 0.02, so the first logits sit near zero. The
GPT-2 head starts at scale 1/sqrt(d_model).
