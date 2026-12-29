# Using glassbox in your own code

[The README](../README.md#try-it) has a short example that trains a model and generates text.

`arch` picks one of two presets:

|                   | `arch="gpt2"`      | `arch="llama"`              |
| ----------------- | ------------------ | --------------------------- |
| Normalization     | LayerNorm          | RMSNorm                     |
| Positions         | learned embeddings | rotary (RoPE)               |
| Feed-forward      | GELU MLP           | SwiGLU                      |
| Output projection | its own matrix     | tied to the token embedding |

Each piece can also be set on its own (`norm`, `ff`, `use_rope`, `tie_weights`, and
`attn_bias` for the biases that GPT-2's own weights have). Pass `n_kv_heads` smaller than `n_heads` for grouped-query
attention, where several query heads share one key and value head.
`generate_cached` keeps a KV cache and, within the context window, produces
the same text as `generate` for the same seed.

`BPEDataset(text, block_size, vocab_size=512)` has the same interface as
`CharDataset` but uses byte-level BPE tokens, so any valid Unicode text can be
encoded, prompts included. Pass `tokenizer=` to encode a held-out split with the
training split's vocabulary.

`residual_stream(model, idx)` returns the residual stream after the
embeddings and after each block. `fit_linear_probe(features, labels)` fits
logistic regression to it, and `probe_predict` scores new data.
