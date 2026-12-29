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

It's for learning, and the models it trains are small. The same code also runs the smallest
[GPT-2 that OpenAI published](#write-with-the-real-gpt-2), and every layer of it matches
PyTorch. Two experiments use it: one compares
[characters with BPE tokens](#characters-or-bpe-tokens), the other asks
[what a linear probe reads from each layer](#what-does-a-linear-probe-read-from-each-layer).

**Status: complete.** It does what I built it to do. I'll fix bugs, but I'm not
adding features.

There's no PyTorch and no autograd, the part of a framework that works out the
gradients for you. Attention, LayerNorm, RMSNorm, GELU, SwiGLU, RoPE, softmax and
cross-entropy each get a forward and a backward you can read in one sitting.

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

Glassbox needs Python 3.11 or newer and NumPy. Check with
`python3 --version`. The `python3` that comes with Apple's developer tools is
3.9; get a newer one from [python.org](https://www.python.org/downloads/) or
with `brew install python`, then open a new terminal. On Debian and Ubuntu you
also need the `python3-venv` package.

```bash
git clone https://github.com/devfrankduah/glassbox.git
cd glassbox
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pytest
python -m glassbox.demo
```

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that
script by default.) Once the virtual environment is active, `python` means the
Python you created it with, and `pip` installs into it. (Homebrew's Python
won't let `pip` install packages outside one.)

The demo checks the gradients, trains, generates text, and writes attention
heatmaps to `glassbox_out/`. There's nothing to build. The other commands also
run from the repo root:

| Command | What it does |
| ------- | ------------ |
| `python -m glassbox.gradcheck` | checks the backward of matmul, softmax, LayerNorm, GELU and cross-entropy against a numerical gradient, and exits with 1 if any is wrong |
| `python -m glassbox.web` | serves a local dashboard at http://localhost:8000 (change the port with `--port`) |
| `python -m pytest tests -q` | runs the full test suite |

## Write with the real GPT-2

```text
$ python -m glassbox.gpt2 "The three laws of robotics are"
The three laws of robotics are similar.

First, if you're flying with a rocket, you can fly with a robot, and if you're flying alone (with an autonomous vehicle) you can move with one or more
```

The first time, this downloads GPT-2's weights (548 MB) and checks them. It still needs nothing
but NumPy: the tokens come from a copy of [cleave](https://github.com/devfrankduah/cleave), and the
model is the same code that the demo trains. GPT-2 continues a text and doesn't answer questions.
[docs/gpt2.md](docs/gpt2.md) says how the weights fit, and how each layer was compared with PyTorch.

## Use it as a library

From the cloned folder:

```python
from glassbox import GPT, CharDataset, train, generate

text = "to be or not to be that is the question " * 40   # or open("yours.txt").read()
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

Each piece can also be set on its own (`norm`, `ff`, `use_rope`, `tie_weights`,
and `attn_bias` for the biases that GPT-2's own weights have). Pass
`n_kv_heads` smaller than `n_heads` for grouped-query attention, where several
query heads share one key and value head. `generate_cached` keeps a KV cache
and, within the context window, produces the same text as `generate` for the
same seed.

`BPEDataset(text, block_size, vocab_size=512)` has the same interface as
`CharDataset` but uses byte-level BPE tokens, so any valid Unicode text can be
encoded, prompts included. Pass `tokenizer=` to encode a held-out split with the
training split's vocabulary.

`residual_stream(model, idx)` returns the residual stream after the
embeddings and after each block. `fit_linear_probe(features, labels)` fits
logistic regression to it, and `probe_predict` scores new data.

## How the gradients are checked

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
  models. CI runs it. [docs/gpt2.md](docs/gpt2.md) has the results.

## The test behind each claim

These tests are in `tests/test_glassbox.py`. `python tests/readme_claims.py` checks
that every claim here names a test that exists, and CI runs it.

| Claim | Test |
| ----- | ---- |
| Each primitive's backward matches a numerical gradient: matmul, softmax, LayerNorm, GELU and the fused softmax cross-entropy | `test_all_primitive_gradients_pass` |
| So do RMSNorm, RoPE, SwiGLU, multi-head attention, grouped-query attention with its four weights, and every weight in both full models: the embeddings, the norms, each head's query, key and value, the output projection and the feed-forward layer | `test_rmsnorm_gradient`, `test_rope_gradient_and_norm_preserving`, `test_swiglu_gradient`, `test_attention_input_gradient`, `test_gqa_gradient`, `test_gqa_weight_gradients`, `test_full_model_gradient`, `test_full_model_gradient_llama` |
| With biases in attention and one matrix for reading and writing, as GPT-2 has them, every weight's gradient matches too | `test_gradients_with_attention_biases_and_tied_weights` |
| A GPT-2 checkpoint fills every weight of the model. One with a missing weight, a spare one or other bytes than the published ones is refused | `test_a_gpt2_checkpoint_fills_every_weight`, `test_a_checkpoint_that_doesnt_fit_is_refused` |
| The causal mask is lower-triangular, and each row of attention is a distribution over its own position and earlier ones | `test_causal_mask_is_lower_triangular`, `test_attention_weights_are_causal_and_normalized` |
| RoPE keeps vector lengths, and a query-key dot product depends only on the distance between them | `test_rope_gradient_and_norm_preserving`, `test_rope_dot_product_depends_only_on_relative_position` |
| The Llama preset uses RMSNorm, RoPE, SwiGLU and a tied output projection, and both presets learn | `test_llama_arch_learns`, `test_weight_tying_shares_embedding`, `test_model_actually_learns` |
| Adam drives a quadratic to its minimum | `test_adam_decreases_a_quadratic` |
| Within the context window, `generate_cached` gives the same text and the same logits as the uncached path, whether each head has its own keys and values, each pair of heads shares them, or all the heads do | `test_kv_cache_matches_slow_path`, `test_kv_cache_greedy_matches_uncached_for_mha_gqa_mqa`, `test_kv_cache_logits_match_full_forward_for_mha_gqa_mqa` |
| The KV cache stays a window of `block_size` positions, and grouped-query attention makes it `n_heads / n_kv_heads` times smaller | `test_kv_cache_is_bounded_to_block_size`, `test_gqa_kv_cache_shrinks_by_head_ratio` |
| Over model seeds 0 to 9, the Llama preset starts within 0.06 of ln(vocab), and the GPT-2 preset starts above the Llama preset in 9 | `test_readme_initial_loss_claim_across_ten_seeds` |
| `BPEDataset` round-trips any valid Unicode text, keeps to its vocabulary size, and encodes a held-out split with the training split's tokenizer | `test_bpe_dataset_roundtrips_training_and_unseen_text`, `test_bpe_dataset_compresses_and_honors_vocab_size`, `test_bpe_dataset_heldout_split_reuses_the_training_tokenizer`, `test_bpe_dataset_batches_are_shifted_windows_a_model_can_train_on` |
| Loading a tokenizer file never runs code in it: pickled data is refused | `test_loading_a_tokenizer_refuses_pickled_data` |
| `residual_stream` gives one state per depth, ending at the logits, and a linear probe finds a linear label but not a shuffled one | `test_residual_stream_has_one_state_per_depth_and_ends_at_the_logits`, `test_linear_probe_finds_a_linear_label_and_not_a_shuffled_one` |
| The probe experiment runs end to end on a small text | `test_probe_experiment_helpers`, `test_probe_experiment_runs_end_to_end_on_a_small_text` |

The two experiment tables further down come from the full runs described
with them. They download Tiny Shakespeare, so CI doesn't rerun them.

## What's inside

Each file in `glassbox/` holds one idea.

| File                                   | What it does                                                                                         |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `glassbox/tensor_ops.py`               | matmul, bias, softmax, LayerNorm, RMSNorm, GELU and cross-entropy, with backward                     |
| `glassbox/rope.py`                     | rotary position embeddings                                                                           |
| `glassbox/attention.py`                | causal self-attention, multi-head and grouped-query attention, the KV cache                          |
| `glassbox/model.py`                    | pre-norm residual blocks, GELU and SwiGLU feed-forwards, weight tying, `GPT`                         |
| `glassbox/optimizer.py`                | Adam with bias correction                                                                            |
| `glassbox/data.py`                     | character and BPE datasets, training loop, sampling with and without the cache                       |
| `glassbox/bpe.py`                      | byte-level BPE tokenizer, vendored from cleave (the source commit is in the file)                    |
| `glassbox/gpt2.py`                     | loads GPT-2's published weights and writes with them                                                 |
| `glassbox/gpt2_tokens.py`              | GPT-2's own tokens, vendored from cleave too                                                         |
| `glassbox/gradcheck.py`                | numerical gradients and the relative-error check                                                     |
| `glassbox/interpret.py`                | attention heatmaps as SVG, a plain-language read of each head, the residual stream and linear probes |
| `glassbox/web.py`                      | the dashboard: train with live loss over Server-Sent Events, generate, inspect                       |
| `glassbox/demo.py`                     | the whole pipeline in one run                                                                        |
| `experiments/char_vs_bpe.py`           | the characters-or-BPE comparison below                                                               |
| `experiments/probe_layers.py`          | the linear-probe experiment below                                                                    |
| `docs/concepts/kv-cache.md`            | how the KV cache works, and what grouped-query attention saves                                       |
| `docs/gpt2.md`                         | how GPT-2's weights fit this model, and the comparison with PyTorch                                  |
| `notebooks/train_glassbox_colab.ipynb` | the same code on Colab, with a larger model and more data                                            |
| `tests/test_glassbox.py`               | every test the claims table names, and more; runs with or without pytest                             |
| `tests/against_pytorch.py`             | compares every layer and gradient with PyTorch; needs `torch` and `transformers`                     |
| `tests/readme_claims.py`               | checks that every claim in the table names a test that exists                                        |
| `Makefile`                             | `make gradcheck`, `make demo`, `make test` and `make web`                                            |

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
  [docs/concepts/kv-cache.md](docs/concepts/kv-cache.md).

In the dashboard, the Llama preset starts training at a loss near ln(vocab),
the score of a uniform guess, while the GPT-2 preset usually starts higher.
Over model seeds 0 to 9 (2 layers, `d_model` 64, 4 heads), the Llama start stays
within 0.06 of ln(vocab) every time, and the GPT-2 start is above the Llama start in 9 of the 10 (seed 4 is
the exception).
The difference comes from initialization. The tied output projection reuses
token embeddings drawn at scale 0.02, so the first logits sit near zero. The
GPT-2 head starts at scale 1/sqrt(d_model).

## Characters or BPE tokens?

`python experiments/char_vs_bpe.py` trains the same model (the GPT-2 preset with 2
layers, `d_model` 64 and 4 heads) on the first 90% of Tiny Shakespeare, about 1M
characters, once on characters and once on BPE tokens with a 512-token vocabulary
learned from that 90% only. Steps (2,000), batch size (16), learning rate (3e-3,
with Adam) and seed are the same. Both are scored on the last 10%, in windows
that don't overlap, in bits per character: total held-out cross-entropy in bits
over the characters it covers. Loss per token can't be
compared, since a BPE token covers about 1.9 characters of the held-out
text (and 2.0 of the training text, which sets the context and text-read
columns). Three seeds each:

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

What this doesn't settle: the BPE models have 55,000 to 57,000 more
parameters, all in the embedding and output layers. It's also one corpus,
one small model and short training. Around 2.5 bits per character is far
from what a well-trained model reaches, and the gap could change with
longer training. The script downloads Tiny Shakespeare (1.1 MB) once,
checks its SHA-256, and takes about 12 minutes on two CPU threads.

## What does a linear probe read from each layer?

`python experiments/probe_layers.py` trains a 4-layer character model (the GPT-2
preset with `d_model` 64 and 4 heads, 2,000 steps) on the first 90% of Tiny
Shakespeare. At each depth of its
residual stream it then fits a linear probe (logistic regression) for one
question: is the next character whitespace? Probes are fitted on 25,600
positions from the first half of the held-out 10% and scored on 25,600 from
the second half. Three model seeds; each cell is the mean, with the range
over seeds in brackets:

| Residual stream | Trained model | Untrained model | Control task | Selectivity | Shuffled labels |
| --------------- | ------------: | --------------: | -----------: | ----------: | --------------: |
| embeddings | 85.7% (85.7 to 85.8) | 84.2% (83.9 to 84.6) | 99.7% (99.6 to 99.8) | -13.9 points | 81.2% (81.2 to 81.2) |
| after block 1 | 87.8% (87.4 to 88.0) | 81.4% (81.2 to 81.4) | 97.7% (95.9 to 98.8) | -9.9 points | 81.2% (81.2 to 81.2) |
| after block 2 | 89.7% (88.8 to 90.7) | 81.3% (81.2 to 81.4) | 97.2% (94.9 to 98.7) | -7.6 points | 81.2% (81.2 to 81.2) |
| after block 3 | 91.0% (90.3 to 91.5) | 81.2% (81.2 to 81.3) | 96.7% (94.0 to 98.5) | -5.7 points | 81.2% (81.2 to 81.2) |
| after block 4 | 91.8% (91.6 to 91.9) | 81.2% (81.2 to 81.2) | 96.1% (93.6 to 97.7) | -4.4 points | 81.2% (81.2 to 81.2) |

Two baselines need no probe: always answering "not whitespace" scores 81.2%,
and answering from the current character alone, with no model, scores 85.8%.

- **The embedding layer finds nothing the model computed.** 85.7% is the
  current-character lookup. A probe on the embeddings is reading which
  character is there, and after "," or "." the next one is usually whitespace.
- **Each block adds less than the one before**: 2.1, 1.9, 1.3 and 0.8
  points, up to 91.8% after block 4. Those 6 points over the lookup are the
  part a probe can credit to context the model built.
- **A random network looks almost as good at the embeddings** (84.2%),
  because random vectors are enough for a linear probe to tell 65 characters
  apart. Its later layers fall to the majority class: untrained, the first
  block adds a vector about 25 times the size of the embeddings (norm 5.7
  against 0.22), so the character is only there nonlinearly.
- **Selectivity is negative everywhere, and here that's misleading.** In the
  control task (Hewitt and Liang, 2019) each character type gets a random
  label, so the label is fixed by the current character and a perfect score
  is possible. The real task can't reach 100%, since the next character is
  uncertain. Task minus control compares two different ceilings. What the
  control column does show is that the current character stays readable at
  every depth (96 to 99.7%).
- **Shuffled labels give exactly the majority class** at every depth: a
  65-parameter probe can't memorize 25,600 random labels, so the high
  numbers aren't capacity alone.

The run takes about 5 minutes on two CPU threads (this one took 298
seconds). It's one small model, one property and three seeds. The three seeds
stay within 2 points of each other on the whitespace probe and within 4.5 on
the control task, but a different property or a bigger model could behave
differently.

## Limitations

- It's a teaching model: small, character-level by default, trained on a
  little text. It isn't a competitive language model.
- The head descriptions from `interpret.py` are heuristics, a starting point to
  check rather than a claim about what a head computes.
- Past the trained context length, `generate` crops the text to the last
  `block_size` tokens and predicts about as well as before. `generate_cached` clamps
  positions and slides the KV window, so it predicts much worse there, and the two
  can give different text.
- There's no dropout and no learning-rate schedule.
- A model you trained can't be saved, and GPT-2's are the only published weights it can load.
- GPT-2 runs on the CPU here, one attention head at a time: about 10 seconds for 40 tokens on two
  cores, loading included.
- Multi-head attention loops over its heads, which is easier to read than one
  batched tensor op and slower. Grouped-query attention is batched.
- NumPy on a CPU is slow. The Colab notebook trains a larger config, still on the
  CPU; anything bigger belongs in a framework.

## Related repos

- [cleave](https://github.com/devfrankduah/cleave): the byte-level BPE
  tokenizer that `glassbox/bpe.py` is a copy of, with its own docs and a
  browser version.
- [forge](https://github.com/devfrankduah/forge): LoRA and DoRA fine-tuning in
  NumPy, on an earlier copy of this transformer, and one LoRA layer with an int8
  base.
- [winnow](https://github.com/devfrankduah/winnow): an MCP server that turns
  documents into compact Markdown and scans them for prompt injection. It also
  keeps the MCP tool definitions you approve and shows what changed in them. It has
  no model in it and shares no code with glassbox.

## License

MIT. See [LICENSE](LICENSE).
