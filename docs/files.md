# What's in the repository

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
| `experiments/char_vs_bpe.py`           | the characters-or-BPE comparison                                                               |
| `experiments/probe_layers.py`          | the linear-probe experiment                                                                    |
| `docs/concepts/kv-cache.md`            | how the KV cache works, and what grouped-query attention saves                                       |
| `docs/gpt2.md`                         | how GPT-2's weights fit this model, and the comparison with PyTorch                                  |
| `docs/gpt2-run.svg`                    | the recording in the README, which `docs/record_gpt2.py` draws from `docs/gpt2-run/`                 |
| `docs/one-sentence.md`                 | one sentence through the real GPT-2, for people who don't program. `docs/follow_sentence.py` runs it and draws the pictures from `docs/one-sentence.json` |
| `docs/gpt2-run/`                       | what that comparison printed on GitHub, whole and unchanged                                          |
| `docs/attention-head.svg`              | one of the eight pictures that the demo saves                                                        |
| `notebooks/train_glassbox_colab.ipynb` | the same code on Colab, with a larger model and more data                                            |
| `tests/test_glassbox.py`               | every test [the claims table](tests.md) names, and more; runs with or without pytest                             |
| `tests/against_pytorch.py`             | compares every layer and gradient with PyTorch; needs `torch` and `transformers`                     |
| `tests/claims.py`                      | checks that every claim in the table names a test that exists                                        |
| `.github/workflows/gpt2.yml`           | runs that comparison and the one sentence with the real GPT-2 on GitHub                              |
| `Makefile`                             | `make gradcheck`, `make demo`, `make test` and `make web`                                            |
