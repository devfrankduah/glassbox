"""
Tests for Glassbox. The most important ones are the GRADIENT CHECKS: they
prove the hand-written backward passes are mathematically correct by comparing
them to numerical gradients. If those pass, the model's learning is trustworthy
rather than coincidental.

Run:  python -m pytest tests/ -q     (or: python tests/test_glassbox.py)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np

from glassbox.tensor_ops import Matmul, Softmax, LayerNorm, GELU, CrossEntropy
from glassbox.attention import MultiHeadAttention, causal_mask
from glassbox.model import GPT
from glassbox.optimizer import Adam
from glassbox.data import CharDataset, train, generate
from glassbox.gradcheck import numerical_grad, rel_error, run_all_checks
from glassbox.interpret import attention_svg, summarize_head


# ---------------------------------------------------------------------------
# Gradient checks (the core correctness guarantee)
# ---------------------------------------------------------------------------

def test_all_primitive_gradients_pass():
    assert run_all_checks(seed=0) is True

def test_attention_input_gradient():
    rng = np.random.default_rng(1)
    B, T, C = 2, 4, 8
    x = rng.standard_normal((B, T, C)).astype(np.float64)
    w = rng.standard_normal((B, T, C))
    mha = MultiHeadAttention(C, 2, rng)
    for h in mha.heads:
        h.Wq = h.Wq.astype(np.float64); h.Wk = h.Wk.astype(np.float64); h.Wv = h.Wv.astype(np.float64)
    mha.Wo = mha.Wo.astype(np.float64)
    def f(xx): return float(np.sum(mha.forward(xx) * w))
    mha.forward(x); dx = mha.backward(w)
    assert rel_error(dx, numerical_grad(f, x.copy())) < 1e-4

def test_full_model_gradient():
    rng = np.random.default_rng(0)
    V, B, T = 7, 2, 5
    m = _float64_model(V, T)
    idx = rng.integers(0, V, size=(B, T))
    tgt = rng.integers(0, V, size=(B, T))
    def f(WW):
        m.Wout = WW
        _, l = m.forward(idx, tgt)
        return float(l)
    m.forward(idx, tgt); m.backward()
    num = numerical_grad(f, m.Wout.copy())
    m.forward(idx, tgt); m.backward()
    assert rel_error(m.dWout, num) < 1e-4


# ---------------------------------------------------------------------------
# Attention mechanics
# ---------------------------------------------------------------------------

def test_causal_mask_is_lower_triangular():
    m = causal_mask(4)
    assert m[0].sum() == 1 and m[3].sum() == 4      # row i allows i+1 positions
    assert not m[0, 1]                               # pos 0 cannot see pos 1

def test_attention_weights_are_causal_and_normalized():
    rng = np.random.default_rng(2)
    B, T, C = 1, 5, 8
    x = rng.standard_normal((B, T, C)).astype(np.float32)
    mha = MultiHeadAttention(C, 2, rng)
    mha.forward(x)
    att = mha.attention_maps()[0][0]                 # (T,T)
    assert np.allclose(att.sum(-1), 1.0, atol=1e-5)  # rows are distributions
    assert np.allclose(np.triu(att, 1), 0.0)         # no attention to the future


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def test_adam_decreases_a_quadratic():
    # minimize f(w) = sum(w^2); grad = 2w. Adam should drive w toward 0.
    w = np.array([5.0, -3.0, 1.0])
    opt = Adam(lr=0.1)
    for _ in range(200):
        opt.step([(w, 2 * w)])
    assert np.all(np.abs(w) < 0.5)


# ---------------------------------------------------------------------------
# End-to-end learning (the payoff)
# ---------------------------------------------------------------------------

def test_model_actually_learns():
    text = ("to be or not to be that is the question ") * 40
    ds = CharDataset(text, block_size=16)
    m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=2,
            block_size=16, seed=0)
    hist = train(m, ds, steps=120, batch_size=16, lr=3e-3, log_every=1000)
    # loss should drop substantially -- proof the whole pipeline works
    assert hist[-1] < hist[0] * 0.5

def test_generation_returns_right_length():
    text = ("hello world ") * 30
    ds = CharDataset(text, block_size=8)
    m = GPT(vocab_size=ds.vocab_size, d_model=16, n_heads=2, n_layers=1,
            block_size=8, seed=0)
    out = generate(m, ds, "hello", n_new=10, seed=1)
    assert len(out) == len("hello") + 10


# ---------------------------------------------------------------------------
# Interpretability
# ---------------------------------------------------------------------------

def test_attention_svg_is_valid():
    import xml.dom.minidom as MD
    rng = np.random.default_rng(0)
    att = rng.random((5, 5)); att = np.tril(att); att /= att.sum(-1, keepdims=True)
    svg = attention_svg(att, list("hello"), title="t")
    MD.parseString(svg)
    assert svg.startswith("<svg")

def test_summarize_head_detects_previous_token_pattern():
    # a head that always attends to the previous token
    T = 6
    att = np.zeros((T, T))
    att[0, 0] = 1.0
    for i in range(1, T):
        att[i, i - 1] = 1.0
    assert "PREVIOUS" in summarize_head(att)


def _float64_model(V, T):
    m = GPT(vocab_size=V, d_model=8, n_heads=2, n_layers=2, block_size=T, seed=0)
    def c(a): return a.astype(np.float64)
    m.tok_emb = c(m.tok_emb); m.pos_emb = c(m.pos_emb); m.Wout = c(m.Wout)
    m.ln_f.gamma = c(m.ln_f.gamma); m.ln_f.beta = c(m.ln_f.beta)
    for blk in m.blocks:
        blk.ln1.gamma = c(blk.ln1.gamma); blk.ln1.beta = c(blk.ln1.beta)
        blk.ln2.gamma = c(blk.ln2.gamma); blk.ln2.beta = c(blk.ln2.beta)
        blk.attn.Wo = c(blk.attn.Wo)
        for h in blk.attn.heads:
            h.Wq = c(h.Wq); h.Wk = c(h.Wk); h.Wv = c(h.Wv)
        blk.ff.W1 = c(blk.ff.W1); blk.ff.b1 = c(blk.ff.b1)
        blk.ff.W2 = c(blk.ff.W2); blk.ff.b2 = c(blk.ff.b2)
    return m


# ---------------------------------------------------------------------------
# Modern architecture: RMSNorm, RoPE, SwiGLU, weight tying, KV-cache
# ---------------------------------------------------------------------------

def test_rmsnorm_gradient():
    from glassbox.tensor_ops import RMSNorm
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 8)).astype(np.float64)
    w = rng.standard_normal((4, 8))
    rms = RMSNorm(8); rms.gamma = rng.standard_normal((8,))
    def f(xx):
        m = RMSNorm(8); m.gamma = rms.gamma
        return float(np.sum(m.forward(xx) * w))
    rms.forward(x); dx, dg = rms.backward(w)
    assert rel_error(dx, numerical_grad(f, x.copy())) < 1e-4

def test_rope_gradient_and_norm_preserving():
    from glassbox.rope import RoPE
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 5, 8)).astype(np.float64)
    w = rng.standard_normal((2, 5, 8))
    rope = RoPE(8, max_seq=16)
    rope.cos = rope.cos.astype(np.float64); rope.sin = rope.sin.astype(np.float64)
    def f(xx): return float(np.sum(rope.apply(xx) * w))
    rope.apply(x); dx = rope.backward(w)
    assert rel_error(dx, numerical_grad(f, x.copy())) < 1e-4
    # rotations preserve vector length
    v = rng.standard_normal((1, 3, 8))
    assert np.allclose(np.linalg.norm(v, axis=-1), np.linalg.norm(rope.apply(v), axis=-1))

def test_swiglu_gradient():
    from glassbox.model import SwiGLU
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 4, 8)).astype(np.float64)
    w = rng.standard_normal((2, 4, 8))
    ff = SwiGLU(8, rng)
    ff.Wg = ff.Wg.astype(np.float64); ff.Wu = ff.Wu.astype(np.float64); ff.Wd = ff.Wd.astype(np.float64)
    def f(xx): return float(np.sum(ff.forward(xx) * w))
    ff.forward(x); dx = ff.backward(w)
    assert rel_error(dx, numerical_grad(f, x.copy())) < 1e-4

def test_llama_arch_learns():
    text = ("to be or not to be that is the question ") * 40
    ds = CharDataset(text, block_size=16)
    m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=2,
            block_size=16, seed=0, arch="llama")
    # confirm it really is llama-configured
    assert m.use_rope and m.tie_weights and m.norm_kind == "rmsnorm" and m.ff_kind == "swiglu"
    hist = train(m, ds, steps=120, batch_size=16, lr=3e-3, log_every=1000)
    assert hist[-1] < hist[0] * 0.5

def test_weight_tying_shares_embedding():
    ds_vocab = 10
    m = GPT(vocab_size=ds_vocab, d_model=16, n_heads=2, n_layers=1,
            block_size=8, seed=0, arch="llama")
    # tied: no separate Wout, output projection is the embedding transpose
    assert m.Wout is None
    assert m._out_weight().shape == (16, ds_vocab)
    assert np.allclose(m._out_weight(), m.tok_emb.T)

def test_kv_cache_matches_slow_path():
    from glassbox.data import generate, generate_cached
    text = ("to be or not to be that is the question ") * 40
    ds = CharDataset(text, block_size=64)
    for arch in ("gpt2", "llama"):
        m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=2,
                block_size=64, seed=0, arch=arch)
        train(m, ds, steps=60, batch_size=16, lr=3e-3, log_every=1000)
        # within the context window, cached and uncached must be identical
        slow = generate(m, ds, "to be ", 20, seed=3, temperature=0.9)
        fast = generate_cached(m, ds, "to be ", 20, seed=3, temperature=0.9)
        assert slow == fast, f"{arch}: cache changed output"

def test_full_model_gradient_llama():
    # gradient-check the llama config end to end (RoPE + RMSNorm + SwiGLU + tying)
    rng = np.random.default_rng(0)
    V, B, T = 7, 2, 5
    m = GPT(vocab_size=V, d_model=8, n_heads=2, n_layers=2, block_size=T, seed=0, arch="llama")
    def c(a): return a.astype(np.float64) if a is not None else None
    m.tok_emb = c(m.tok_emb)
    m.rope.cos = m.rope.cos.astype(np.float64); m.rope.sin = m.rope.sin.astype(np.float64)
    for norm in [m.ln_f] + [b.ln1 for b in m.blocks] + [b.ln2 for b in m.blocks]:
        norm.gamma = c(norm.gamma)
    for b in m.blocks:
        b.attn.Wo = c(b.attn.Wo)
        for h in b.attn.heads:
            h.Wq = c(h.Wq); h.Wk = c(h.Wk); h.Wv = c(h.Wv)
        b.ff.Wg = c(b.ff.Wg); b.ff.Wu = c(b.ff.Wu); b.ff.Wd = c(b.ff.Wd)
    idx = rng.integers(0, V, size=(B, T))
    tgt = rng.integers(0, V, size=(B, T))
    def f_tok(TT):
        m.tok_emb = TT
        _, l = m.forward(idx, tgt); return float(l)
    m.forward(idx, tgt); m.backward()
    assert rel_error(m.dtok, numerical_grad(f_tok, m.tok_emb.copy())) < 1e-3





# ---------------------------------------------------------------------------
# Regression tests for code-review fixes
# ---------------------------------------------------------------------------

def test_kv_cache_is_bounded_to_block_size():
    # Bug found in review: the KV cache grew unbounded past the context window
    # (a memory leak AND a correctness issue -- attending over unseen context).
    from glassbox.data import generate_cached
    ds = CharDataset(("to be or not to be ") * 40, block_size=16)
    m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=1,
            block_size=16, seed=0, arch="llama")
    train(m, ds, steps=30, batch_size=16, lr=3e-3, log_every=1000)
    generate_cached(m, ds, "to be ", 100, seed=1)   # 100 >> block_size
    klen = m.blocks[0].attn.heads[0]._k_cache.shape[1]
    assert klen <= 16, f"cache grew to {klen}, should be capped at block_size"

def test_long_generation_past_window_does_not_crash():
    # Bug found in review: generating past block_size overflowed the RoPE /
    # learned-position tables. Must clamp and keep running.
    from glassbox.data import generate_cached
    ds = CharDataset(("to be or not to be ") * 40, block_size=16)
    for arch in ("gpt2", "llama"):
        m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=1,
                block_size=16, seed=0, arch=arch)
        train(m, ds, steps=20, batch_size=16, lr=3e-3, log_every=1000)
        out = generate_cached(m, ds, "to be ", 80, seed=1)  # 80 >> 16
        assert len(out) == len("to be ") + 80

def test_cached_generation_does_not_corrupt_training():
    # Cached generation mutates per-head caches; make sure a later
    # forward/backward still works (no leaked state into the training path).
    import numpy as _np
    from glassbox.data import generate_cached
    rng = _np.random.default_rng(0)
    ds = CharDataset(("to be or not to be ") * 40, block_size=16)
    m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=2,
            block_size=16, seed=0, arch="gpt2")
    train(m, ds, steps=20, batch_size=16, lr=3e-3, log_every=1000)
    generate_cached(m, ds, "to be ", 30, seed=1)
    _, loss = m.forward(*ds.get_batch(16, rng)); m.backward()
    assert _np.isfinite(loss)


# ---------------------------------------------------------------------------
# Grouped-Query Attention (GQA) -- Llama-2/3 / Mistral style
# ---------------------------------------------------------------------------

def test_gqa_gradient():
    from glassbox.attention import GroupedQueryAttention
    rng = np.random.default_rng(3)
    B, T, C = 2, 5, 8
    x = rng.standard_normal((B, T, C)).astype(np.float64)
    w = rng.standard_normal((B, T, C))
    gqa = GroupedQueryAttention(C, n_heads=4, n_kv_heads=2, rng=rng)
    for a in ("Wq", "Wk", "Wv", "Wo"):
        setattr(gqa, a, getattr(gqa, a).astype(np.float64))
    def f(xx): return float(np.sum(gqa.forward(xx) * w))
    gqa.forward(x); dx = gqa.backward(w)
    assert rel_error(dx, numerical_grad(f, x.copy())) < 1e-4

def test_gqa_shared_kv_weight_gradient():
    # the shared-KV-head gradient (repeat then sum-back) is the tricky path
    from glassbox.attention import GroupedQueryAttention
    rng = np.random.default_rng(4)
    B, T, C = 2, 4, 8
    x = rng.standard_normal((B, T, C)).astype(np.float64)
    w = rng.standard_normal((B, T, C))
    gqa = GroupedQueryAttention(C, n_heads=4, n_kv_heads=1, rng=rng)  # MQA extreme
    for a in ("Wq", "Wk", "Wv", "Wo"):
        setattr(gqa, a, getattr(gqa, a).astype(np.float64))
    Wk0 = gqa.Wk.copy()
    def f(WW):
        gqa.Wk = WW; return float(np.sum(gqa.forward(x) * w))
    gqa.forward(x); gqa.backward(w)
    assert rel_error(gqa.dWk, numerical_grad(f, Wk0.copy())) < 1e-4

def test_gqa_kv_cache_saving_ratio():
    from glassbox.attention import GroupedQueryAttention
    rng = np.random.default_rng(0)
    gqa = GroupedQueryAttention(64, n_heads=8, n_kv_heads=2, rng=rng)
    assert gqa.kv_cache_saving() == 4.0

def test_gqa_model_learns():
    ds = CharDataset(("to be or not to be that is the question ") * 40, block_size=16)
    m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=4, n_layers=2,
            block_size=16, seed=0, arch="llama", n_kv_heads=2)
    from glassbox.attention import GroupedQueryAttention
    assert isinstance(m.blocks[0].attn, GroupedQueryAttention)
    hist = train(m, ds, steps=120, batch_size=16, lr=3e-3, log_every=1000)
    assert hist[-1] < hist[0] * 0.6

def test_swiglu_sigmoid_no_overflow():
    # regression: the sigmoid must not overflow on large-magnitude inputs
    from glassbox.model import SwiGLU
    rng = np.random.default_rng(0)
    ff = SwiGLU(8, rng)
    x = np.full((1, 2, 8), -60.0, dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        out = ff.forward(x)
    assert np.all(np.isfinite(out))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed.")
