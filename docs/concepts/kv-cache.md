# The KV cache

## What it is

A language model writes one token at a time. To choose the next token, the
newest position attends over every earlier position, and that needs each
earlier position's key and value vectors. In a causal model those vectors
never change once they're computed, because an earlier token can't see the
tokens that come after it. So there's no reason to compute them again.

The KV cache keeps them. Each step computes the query, key and value for the
new token only, appends the key and value to the cache, and lets the new query
attend over everything stored so far. Without the cache, every step reruns
attention over the whole sequence, which costs O(T^2). With it, a step costs
O(T).

Queries aren't cached: a query is used once, by its own position, at its own
step.

In glassbox, `generate_cached` in `glassbox/data.py` drives this, and each
attention class has a `forward_cached` method in `glassbox/attention.py`. The
cache holds at most `block_size` positions. Once it's full, the oldest position
drops off as each new one arrives.

## What it costs

The cache trades memory for speed. It holds, for every layer, a key and a
value for every KV head at every position:

    numbers in the cache = 2 x layers x kv_heads x positions x head_dim

That grows with context length and with batch size. For a model serving long
prompts, the cache can take more memory than the weights.

`model.kv_cache_nbytes()` reports how many bytes the cache holds right now.

## Why grouped-query attention makes it smaller

In ordinary multi-head attention (MHA), every query head has its own key head
and value head. Grouped-query attention (GQA) keeps all the query heads but
gives them fewer key and value heads, and each KV head serves a group of query
heads. Multi-query attention (MQA) takes this to the end: one KV head shared
by every query head.

The cache only ever stores KV heads, so it shrinks by `n_heads / n_kv_heads`.
With glassbox's 4 query heads:

| Setting | KV heads | Cache size compared with MHA |
| ------- | -------- | ---------------------------- |
| MHA     | 4        | the same                     |
| GQA     | 2        | half                         |
| MQA     | 1        | a quarter                    |

Larger models make the same trade. Llama 2 70B has 64 query heads and 8 KV
heads, so its cache is 8 times smaller than full multi-head attention would
need.

The cost is capacity: fewer KV heads means the query heads in a group all
read the same keys and values. The GQA paper (Ainslie et al., 2023) found
quality close to MHA with speed close to MQA, which is why recent open models
use it.

### How glassbox does it

`GroupedQueryAttention` caches keys and values with shape
`(batch, n_kv_heads, positions, head_dim)`. On each step it repeats every KV
head out to its group of query heads with `np.repeat`, attends, and throws the
repeated copy away. That's the same expansion the training `forward()` uses,
so the two paths can be checked against each other line by line. Production
kernels skip even that temporary copy by reshaping the queries into groups
instead.

## Which tests prove it

All three are in `tests/test_glassbox.py`, and each one runs MHA, GQA and MQA
on both the GPT-2 and Llama presets.

- `test_kv_cache_greedy_matches_uncached_for_mha_gqa_mqa`: with greedy
  decoding, `generate_cached` picks exactly the tokens `generate` picks.
- `test_kv_cache_logits_match_full_forward_for_mha_gqa_mqa`: feeding a sequence
  through the cache one token at a time gives the same logits a full forward
  pass gives at every position. This one catches a key rotated at the wrong
  position, or a KV head paired with the wrong query group, even when the
  greedy tokens happen to survive.
- `test_gqa_kv_cache_shrinks_by_head_ratio`: after the same generation, the GQA
  cache is half the size of the MHA cache and the MQA cache is a quarter. Each
  layer stores `n_kv_heads` heads, and the cache stays at `block_size`
  positions.

Run every KV cache test with:

    python -m pytest tests/ -q -k kv_cache

The cached and uncached paths agree inside the context window. Past it,
`generate` re-encodes the cropped context from position 0 while the cache
keeps each key at the position it was written, so their outputs can differ.
The README's limitations section covers this.
