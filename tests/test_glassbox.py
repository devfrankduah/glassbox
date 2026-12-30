"""
Tests for Glassbox. The most important ones are the GRADIENT CHECKS: they
prove the hand-written backward passes are mathematically correct by comparing
them to numerical gradients. If those pass, the model's learning is trustworthy
rather than coincidental.

Run:  python -m pytest tests/ -q     (or: python tests/test_glassbox.py)
"""

import contextlib
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import warnings
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

import numpy as np

import glassbox
from glassbox.tensor_ops import Matmul, Softmax, LayerNorm, GELU, CrossEntropy
from glassbox.attention import MultiHeadAttention, causal_mask
from glassbox.model import GPT
from glassbox.optimizer import Adam
from glassbox.data import BPEDataset, CharDataset, train, generate
from glassbox.gradcheck import numerical_grad, rel_error, run_all_checks
from glassbox.interpret import attention_svg, summarize_head


# ---------------------------------------------------------------------------
# Gradient checks (the core correctness guarantee)
# ---------------------------------------------------------------------------

def test_gradcheck_command_passes_without_python_warnings():
    proc = subprocess.run([sys.executable, "-m", "glassbox.gradcheck"], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "ALL GRADIENT CHECKS PASSED" in proc.stdout
    assert "Warning" not in proc.stderr
    assert glassbox.numerical_grad is numerical_grad and glassbox.rel_error is rel_error
    assert glassbox.run_all_checks is run_all_checks
    assert not hasattr(glassbox, "no_such_name")

def test_gradcheck_command_fails_when_a_gradient_is_wrong():
    # Doubles GELU's gradient, then runs the module the way `python -m` does.
    code = ("import runpy; from glassbox.tensor_ops import GELU; right = GELU.backward; "
            "GELU.backward = lambda self, grad: 2 * right(self, grad); "
            "runpy.run_module('glassbox.gradcheck', run_name='__main__')")
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 1, proc.stderr
    assert proc.stdout.count("[FAIL]") == 1 and "[FAIL] GELU dx" in proc.stdout
    assert "SOME CHECKS FAILED" in proc.stdout

def test_plain_import_reaches_gradcheck():
    # In a new process: this file has already imported glassbox.gradcheck.
    code = ("import glassbox; assert {'gradcheck', 'rel_error'} <= set(dir(glassbox)); "
            "glassbox.gradcheck.rel_error")
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr

def test_readme_library_example_runs_as_pasted():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        example = f.read().split("```python\n")[1].split("```")[0]
    assert "steps=300" in example
    exec(compile(example.replace("steps=300", "steps=2"), "README.md", "exec"), {})

def test_the_recording_shows_what_the_run_printed():
    import importlib.util
    import xml.dom.minidom as MD
    spec = importlib.util.spec_from_file_location("record_gpt2", os.path.join(ROOT, "docs", "record_gpt2.py"))
    record = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(record)
    drawn = record.PICTURE.read_text(encoding="utf-8")
    assert drawn == record.drawing()
    MD.parseString(drawn)

    def printed(name):
        with open(os.path.join(ROOT, "docs", "gpt2-run", name), encoding="utf-8") as f:
            return f.read().rstrip("\n")
    comparison = printed("comparison.txt").split("\n")
    assert comparison[-1] == "everything agrees" and not any(line.startswith("  FAIL") for line in comparison)
    (_, first), *others = record.scenes()
    assert " ".join(first[1:]).split() == printed("writing.txt").split()
    for _, lines in others:
        shown = 0               # of the run's lines, so that the ones left out have to add up
        for line in lines[1:]:
            if line.endswith(" lines left out]"):
                shown += int(line[1:].split()[0])
            else:
                assert line == comparison[shown], line
                shown += 1
        assert shown == len(comparison)
    text = printed("writing.txt").split("\n", 1)[1]
    for page in ("README.md", os.path.join("docs", "gpt2.md")):
        with open(os.path.join(ROOT, page), encoding="utf-8") as f:
            assert text in f.read(), page

def test_the_page_about_one_sentence_shows_what_the_run_found():
    import importlib.util
    import json
    import xml.dom.minidom as MD
    spec = importlib.util.spec_from_file_location("follow_sentence", os.path.join(ROOT, "docs", "follow_sentence.py"))
    follow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(follow)
    found = json.loads(follow.NUMBERS.read_text(encoding="utf-8"))
    for name, draw in follow.PICTURES.items():
        drawn = (follow.HERE / name).read_text(encoding="utf-8")
        assert drawn == draw(found), name
        MD.parseString(drawn)
    mary, chances, swapped = (found["place of Mary"], *(dict(map(tuple, part["next"])) for part in (found, found["swapped"])))
    heads = {(each["layer"], each["head"]): each for each in found["heads"]}
    most = sorted(heads, key=lambda at: -heads[at]["looks at"][mary])
    assert len(heads) == 144 and tuple(most[:2]) == follow.HEADS[:2]
    without = [heads[at]["Mary without it"] for at in follow.HEADS]
    assert min(without[:2]) > chances[" Mary"] > without[2]
    assert max(chances, key=chances.get) == " Mary" and max(swapped, key=swapped.get) == " John"
    with open(os.path.join(ROOT, "docs", "one-sentence.md"), encoding="utf-8") as f:
        page = " ".join(f.read().split())
    rounds, numbers = found["rounds"], dict(map(tuple, found["tokens"]))
    look, share = [heads[at]["looks at"][mary] for at in follow.HEADS], follow.percent
    for claim in (f"> {found['sentence']} ", f"{len(found['tokens'])} boxes", f"list of {found['vocabulary']:,} pieces",
                  f"Mary is number {numbers[' Mary']}, and both Johns are {numbers[' John']}", f"becomes {found['width']} numbers",
                  f"head 8 gives Mary {share(look[0])}, and without that head her chance goes up from {share(chances[' Mary'])} to {share(without[0])}",
                  f"head 11 gives her {share(look[1])}, and without it her chance goes up to {share(without[1])}",
                  f"head 1 gives her {share(look[2])}, and without it her chance goes down to {share(without[2])}",
                  "it's {}, and then {} and {}. After".format(rounds[0]["best"][0].strip(), ", ".join(
                      each["best"][0].strip() for each in rounds[1:10]), rounds[10]["best"][0].strip()),
                  f"with {share(rounds[11]['best'][1])} and then {share(rounds[12]['best'][1])}",
                  "from {:,} to {} after layer 9, {} after layer 10, and {} after layer 11".format(
                      *(rounds[at]["place of Mary"] for at in (0, 9, 10, 11))),
                  *("to: " + ", ".join(f"{word.strip()} {share(chance)}" for word, chance in part["next"][:5])
                    for part in (found, found["swapped"])), f"goes on: *{found['goes on'].strip()}*"):
        assert claim in page, claim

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

def _check_every_weight(m, idx, tgt):
    # An embedding's gradient passes through every block's input gradient but
    # never through a weight gradient like dWq or dgamma, so each weight the
    # optimizer updates gets its own numerical check.
    def loss(_): return float(m.forward(idx, tgt)[1])
    m.forward(idx, tgt); m.backward()
    analytic = [(p, g.copy()) for p, g in m.params_and_grads()]
    for i, (p, g) in enumerate(analytic):
        assert p.dtype == np.float64, (i, p.shape)
        assert rel_error(g, numerical_grad(loss, p)) < 1e-4, (i, p.shape)
    return len(analytic)

def test_full_model_gradient():
    rng = np.random.default_rng(0)
    V, B, T = 7, 2, 5
    m = _float64_model(V, T)
    idx = rng.integers(0, V, size=(B, T))
    tgt = rng.integers(0, V, size=(B, T))
    # embeddings, Wout and ln_f's gain and bias, then per block: ln1's gain and
    # bias, Wo, Wq/Wk/Wv for each of 2 heads, ln2's gain and bias, W1/b1/W2/b2
    assert _check_every_weight(m, idx, tgt) == 5 + 2 * (2 + 1 + 2 * 3 + 2 + 4)


def test_loss_is_right_for_a_token_the_model_rules_out():
    # The score is so low that its probability is 0 in floating point. The loss is
    # still the gap between the two scores, not infinite or capped.
    for dtype in (np.float32, np.float64):
        logits = np.array([[0.0, -1000.0], [3.0, 3.0]], dtype=dtype)
        loss = CrossEntropy().forward(logits, np.array([1, 0]))
        assert abs(loss - (1000 + np.log(2)) / 2) < 1e-4, (dtype.__name__, loss)


# ---------------------------------------------------------------------------
# GPT-2's published weights. tests/against_pytorch.py compares them with Hugging
# Face's GPT-2. These need no download.
# ---------------------------------------------------------------------------

def _gpt2_file(path, vocab=11, d=6, dtype=np.float32, prefix="", drop=(), **extra):
    """Writes a tiny GPT-2 checkpoint with random weights, and returns its arrays."""
    rng = np.random.default_rng(3)
    shapes = {"wte.weight": (vocab, d), "wpe.weight": (5, d), "ln_f.weight": (d,), "ln_f.bias": (d,)}
    for i in range(2):
        shapes |= {f"h.{i}.{name}": shape for name, shape in {
            "ln_1.weight": (d,), "ln_1.bias": (d,), "attn.c_attn.weight": (d, 3 * d), "attn.c_attn.bias": (3 * d,),
            "attn.c_proj.weight": (d, d), "attn.c_proj.bias": (d,), "ln_2.weight": (d,), "ln_2.bias": (d,),
            "mlp.c_fc.weight": (d, 4 * d), "mlp.c_fc.bias": (4 * d,), "mlp.c_proj.weight": (4 * d, d),
            "mlp.c_proj.bias": (d,)}.items()}
        extra[f"h.{i}.attn.bias"] = np.tril(np.ones((5, 5), dtype=bool))      # the causal mask, in older files
    tensors = {name: rng.standard_normal(shape).astype(dtype) for name, shape in shapes.items()} | extra
    header, body = {"__metadata__": {"format": "pt"}}, b""
    for name, array in tensors.items():
        if name in drop:
            continue
        kind = {"float64": "F64", "float32": "F32", "float16": "F16", "bool": "BOOL"}[array.dtype.name]
        header[prefix + name] = {"dtype": kind, "shape": list(array.shape), "data_offsets": [len(body), len(body) + array.nbytes]}
        body += array.tobytes()
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(len(text).to_bytes(8, "little") + text + body)
    return tensors


def test_gradients_with_attention_biases_and_tied_weights():
    from glassbox.gpt2 import load_gpt2
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.safetensors")
        _gpt2_file(path, dtype=np.float64)
        m = load_gpt2(path, n_heads=2)
    idx, tgt = np.random.default_rng(0).integers(0, 11, size=(2, 2, 5))
    logits, _ = m.forward(idx, tgt)
    m.backward()
    # A key's bias has no effect, because the softmax cancels it, so its gradient is only rounding.
    keys = {id(head.bk) for block in m.blocks for head in block.attn.heads}
    checked = 0
    for p, g in [(p, g.copy()) for p, g in m.params_and_grads()]:
        assert p.dtype == g.dtype == np.float64
        if id(p) in keys:
            assert np.max(np.abs(g)) < 1e-14
        else:
            numeric = numerical_grad(lambda _: float(m.forward(idx, tgt)[1]), p)
            # against the largest one: some of these are so small that the numerical one is mostly error
            assert np.max(np.abs(g - numeric)) < 1e-6 * np.max(np.abs(g)), p.shape
            checked += 1
    # the two embeddings, ln_f's gain and bias, then per block: two of those, Wo and its bias, the
    # feed-forward's two weights and biases, and for each of 2 heads its Wq, Wk, Wv, bq and bv
    assert checked == 4 + 2 * (4 + 2 + 4 + 2 * 5)
    m.reset_cache()
    cached = [m.forward_cached(idx[:, t:t + 1], t) for t in range(5)]
    assert np.allclose(np.concatenate(cached, axis=1), logits, rtol=0, atol=1e-12)


def test_grouped_query_attention_has_no_biases():
    try:
        GPT(7, d_model=8, n_heads=2, n_layers=1, block_size=5, n_kv_heads=1, attn_bias=True)
        raise AssertionError("this should have been refused")
    except ValueError as error:
        assert "attn_bias" in str(error)


def test_a_gpt2_checkpoint_fills_every_weight():
    from glassbox.gpt2 import load_gpt2, read_safetensors
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.safetensors")
        tensors = _gpt2_file(path, prefix="transformer.")
        read = {name: array.copy() for name, array in read_safetensors(path).items()}
        assert read.keys() == {"transformer." + name for name in tensors}
        assert all(np.array_equal(read["transformer." + name], array) for name, array in tensors.items())
        m = load_gpt2(path, n_heads=2)
        assert (len(m.blocks), m.block_size, m.tie_weights) == (2, 5, True)
        block = m.blocks[1]
        for ours, name in ((block.ln1.gamma, "ln_1.weight"), (block.ln1.beta, "ln_1.bias"),
                           (block.ln2.gamma, "ln_2.weight"), (block.ln2.beta, "ln_2.bias"),
                           (block.attn.Wo, "attn.c_proj.weight"), (block.attn.bo, "attn.c_proj.bias"),
                           (block.ff.W1, "mlp.c_fc.weight"), (block.ff.b1, "mlp.c_fc.bias"),
                           (block.ff.W2, "mlp.c_proj.weight"), (block.ff.b2, "mlp.c_proj.bias")):
            assert np.array_equal(ours, tensors["h.1." + name]), name
        # Head 1 of layer 1: the second half of each third of the joined matrix.
        joined, head = tensors["h.1.attn.c_attn.weight"], block.attn.heads[1]
        assert np.array_equal(head.Wq, joined[:, 3:6]) and np.array_equal(head.Wk, joined[:, 9:12])
        assert np.array_equal(head.Wv, joined[:, 15:18])
        assert np.array_equal(head.bk, tensors["h.1.attn.c_attn.bias"][9:12])
        idx, tgt = np.random.default_rng(0).integers(0, 11, size=(2, 1, 5))
        m.forward(idx, tgt); m.backward()
        floats = sum(array.size for array in tensors.values() if array.dtype == np.float32)
        assert sum(p.size for p, _ in m.params_and_grads()) == floats


def test_a_checkpoint_that_doesnt_fit_is_refused():
    from glassbox.gpt2 import fetch_weights, load_gpt2
    spare = {"h.0.attn.rotary": np.zeros(3, dtype=np.float32)}
    halves = {"h.0.half": np.zeros(3, dtype=np.float16)}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.safetensors")
        for given, error, words in (({"drop": ("h.1.ln_2.bias",)}, KeyError, "h.1.ln_2.bias"),
                                    (spare, ValueError, "h.0.attn.rotary"), (halves, ValueError, "F16")):
            _gpt2_file(path, **given)
            try:
                load_gpt2(path, n_heads=2)
                raise AssertionError(f"{words} should have been refused")
            except error as found:
                assert words in str(found)
        try:
            fetch_weights(path)
            raise AssertionError("these aren't the published weights")
        except ValueError as found:
            assert "SHA-256" in str(found)


def test_the_gpt2_command_continues_the_prompt():
    from glassbox import gpt2, gpt2_tokens
    with tempfile.TemporaryDirectory() as folder:
        weights, merges = (os.path.join(folder, name) for name in ("model.safetensors", "merges.bpe"))
        _gpt2_file(weights, vocab=259, d=64)         # 256 bytes, two merges and <|endoftext|>
        with open(merges, "w", encoding="utf-8", newline="\n") as f:
            f.write("#version: 0.2\nt h\nth e\n")
        hashes = []
        for path in (weights, merges):
            with open(path, "rb") as f:
                hashes.append(hashlib.sha256(f.read()).hexdigest())
        printed = io.StringIO()
        with (mock.patch.object(gpt2, "FOLDER", folder), mock.patch.object(gpt2, "WEIGHTS_SHA256", hashes[0]),
              mock.patch.object(gpt2_tokens, "MERGES_SHA256", hashes[1]), contextlib.redirect_stdout(printed),
              mock.patch("sys.argv", ["gpt2", "the", "--tokens", "3", "--temperature", "0"])):
            gpt2.main()
        model, tokenizer = gpt2.load_gpt2(weights), gpt2.GPT2Tokenizer.load(merges)
    ids = tokenizer.encode("the")
    assert len(ids) == len(model.blocks[0].attn.heads) == 1
    for _ in range(3):
        ids.append(int(np.argmax(model.forward(np.array([ids]))[0][0, -1])))
    assert printed.getvalue() == tokenizer.decode(ids) + "\n"


# ---------------------------------------------------------------------------
# Attention mechanics
# ---------------------------------------------------------------------------

def test_causal_mask_is_lower_triangular():
    # position i sees itself and every earlier position, and no later one
    assert np.array_equal(causal_mask(4), [[1, 0, 0, 0],
                                           [1, 1, 0, 0],
                                           [1, 1, 1, 0],
                                           [1, 1, 1, 1]])

def test_attention_weights_are_causal_and_normalized():
    from glassbox.attention import GroupedQueryAttention
    rng = np.random.default_rng(2)
    B, T, C = 2, 5, 8
    x = rng.standard_normal((B, T, C)).astype(np.float32)
    for attention, heads in ((MultiHeadAttention(C, 2, rng), 2),
                             (GroupedQueryAttention(C, 4, 2, rng), 4)):
        attention.forward(x)
        att = np.stack(attention.attention_maps())       # (heads,B,T,T)
        assert att.shape == (heads, B, T, T)
        assert np.all(att >= 0) and np.allclose(att.sum(-1), 1.0, atol=1e-5)  # rows are distributions
        assert np.all(np.triu(att, 1) == 0.0)            # exactly no attention to the future


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

def test_adam_decreases_a_quadratic():
    # minimize f(w) = sum(w^2); grad = 2w. Adam should drive w to 0.
    w = np.array([5.0, -3.0, 1.0])
    opt = Adam(lr=0.1)
    opt.step([(w, 2 * w)])
    # with the bias corrected, the first step is lr against the gradient's sign,
    # whatever the gradient's size
    assert np.allclose(w, [4.9, -2.9, 0.9])
    # the second is nearly the same, but not if the step count or the momentum stands still
    opt.step([(w, 2 * w)])
    assert np.allclose(w, [4.800058, -2.800103, 0.800412], rtol=0, atol=1e-6)
    for _ in range(398):
        opt.step([(w, 2 * w)])
    assert np.all(np.abs(w) < 1e-6)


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
    def f_gain(gg):
        m = RMSNorm(8); m.gamma = gg
        return float(np.sum(m.forward(x) * w))
    rms.forward(x); dx, dg = rms.backward(w)
    assert rel_error(dx, numerical_grad(f, x.copy())) < 1e-4
    assert rel_error(dg, numerical_grad(f_gain, rms.gamma.copy())) < 1e-4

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
    # the tied embedding and ln_f's gain, then per block: ln1's gain, Wo,
    # Wq/Wk/Wv for each of 2 heads, ln2's gain, Wg/Wu/Wd
    assert _check_every_weight(m, idx, tgt) == 2 + 2 * (1 + 1 + 2 * 3 + 1 + 3)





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

def test_gqa_weight_gradients():
    # the shared-KV-head gradient (repeat then sum-back) is the tricky path, so
    # try groups of two and all four query heads on one KV head, the way the Llama
    # preset runs it too: with RoPE
    from glassbox.attention import GroupedQueryAttention
    from glassbox.rope import RoPE
    rng = np.random.default_rng(4)
    B, T, C = 2, 4, 8
    x = rng.standard_normal((B, T, C)).astype(np.float64)
    w = rng.standard_normal((B, T, C))
    for n_kv, rope in ((2, None), (1, None), (2, RoPE(C // 4, T))):
        gqa = GroupedQueryAttention(C, n_heads=4, n_kv_heads=n_kv, rng=rng, rope=rope)
        weights = ("Wq", "Wk", "Wv", "Wo")
        for a in weights:
            setattr(gqa, a, getattr(gqa, a).astype(np.float64))
        gqa.forward(x); gqa.backward(w)
        for a in weights:
            W0 = getattr(gqa, a)
            def f(W, a=a):
                setattr(gqa, a, W); return float(np.sum(gqa.forward(x) * w))
            assert rel_error(getattr(gqa, "d" + a), numerical_grad(f, W0.copy())) < 1e-4, (n_kv, rope, a)
            setattr(gqa, a, W0)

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


# n_heads = 4 with 4, 2 and 1 KV heads: ordinary multi-head attention,
# grouped-query attention, and multi-query attention.
_KV_SETTINGS = (("MHA", 4), ("GQA", 2), ("MQA", 1))


def test_kv_cache_greedy_matches_uncached_for_mha_gqa_mqa():
    # The KV cache is a speed-up, not a behavior change: under greedy decoding,
    # generate_cached must pick exactly the tokens generate() picks, however many
    # KV heads the model has. Prompt plus new tokens stay inside the context
    # window, where both paths see the same positions.
    from glassbox.data import generate_cached
    ds = CharDataset(("to be or not to be that is the question ") * 20, block_size=32)
    for arch in ("gpt2", "llama"):
        for name, n_kv in _KV_SETTINGS:
            m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=4, n_layers=2,
                    block_size=32, seed=0, arch=arch, n_kv_heads=n_kv)
            train(m, ds, steps=30, batch_size=8, lr=3e-3, log_every=1000)
            slow = generate(m, ds, "to be ", 24, temperature=0.0)
            fast = generate_cached(m, ds, "to be ", 24, temperature=0.0)
            assert fast == slow, f"{arch}/{name}: the cache changed the greedy output"


def test_kv_cache_logits_match_full_forward_for_mha_gqa_mqa():
    # Stricter than comparing tokens: feeding a sequence through the cache one
    # token at a time must give, at every position, the logits a full forward
    # pass gives there. A wrong RoPE position, or a KV head paired with the
    # wrong group of query heads, shows up here even when the argmax survives.
    rng = np.random.default_rng(0)
    V, T = 11, 12
    for arch in ("gpt2", "llama"):
        for name, n_kv in _KV_SETTINGS:
            m = GPT(vocab_size=V, d_model=32, n_heads=4, n_layers=2,
                    block_size=T, seed=1, arch=arch, n_kv_heads=n_kv)
            idx = rng.integers(0, V, size=(2, T))
            full, _ = m.forward(idx)
            m.reset_cache()
            for t in range(T):
                step = m.forward_cached(idx[:, t:t + 1], t)
                # float32 tolerance: the cached path multiplies one row at a
                # time and the full pass a whole matrix, so they sum in a
                # different order. Measured gaps are about 1e-6; the bugs this
                # test is for move logits by far more than 1e-5.
                assert np.allclose(step[:, 0], full[:, t], rtol=1e-4, atol=1e-5), \
                    (f"{arch}/{name}: cached logits differ from the full pass at position {t} "
                     f"(max gap {np.max(np.abs(step[:, 0] - full[:, t])):.2e})")


def test_gqa_kv_cache_shrinks_by_head_ratio():
    # GQA's selling point, measured instead of assumed. After the same
    # generation, a model with n_kv_heads KV heads holds n_heads / n_kv_heads
    # times less cache than multi-head attention, because each layer stores
    # only its n_kv_heads keys and values. Generating past block_size also
    # checks that the cache stays a window of block_size positions.
    from glassbox.data import generate_cached
    ds = CharDataset(("to be or not to be ") * 10, block_size=16)
    n_layers, n_heads, d_model, block = 2, 4, 32, 16
    hd = d_model // n_heads
    for arch in ("gpt2", "llama"):
        nbytes = {}
        for name, n_kv in _KV_SETTINGS:
            m = GPT(vocab_size=ds.vocab_size, d_model=d_model, n_heads=n_heads,
                    n_layers=n_layers, block_size=block, seed=0, arch=arch,
                    n_kv_heads=n_kv)
            generate_cached(m, ds, "to be ", 40, seed=0)   # 46 positions > block
            nbytes[name] = m.kv_cache_nbytes()
            for blk in m.blocks:
                if n_kv == n_heads:
                    shapes = {h._k_cache.shape for h in blk.attn.heads}
                    assert shapes == {(1, block, hd)}
                else:
                    assert blk.attn._k_cache.shape == (1, n_kv, block, hd)
                    assert blk.attn._v_cache.shape == (1, n_kv, block, hd)
            m.reset_cache()
            assert m.kv_cache_nbytes() == 0
        # 2 (keys and values) x layers x KV heads x positions x head_dim, at
        # 4 bytes a float32. Exact because the cache stays float32 on every
        # NumPy version (test_float32_model_stays_float32).
        for name, n_kv in _KV_SETTINGS:
            assert nbytes[name] == 2 * n_layers * n_kv * block * hd * 4, (arch, name)
        assert nbytes["MHA"] / nbytes["GQA"] == n_heads / 2
        assert nbytes["MHA"] / nbytes["MQA"] == n_heads / 1


def test_float32_model_stays_float32():
    # The weights are float32, so every activation, gradient and cache entry
    # should be too. Under NumPy 2 a NumPy float64 scalar (np.sqrt(...) or
    # np.float64) multiplied into a float32 array promotes the whole array to
    # float64; NumPy 1 kept it float32. One such constant anywhere silently
    # doubles memory and makes results depend on the NumPy version.
    from glassbox.data import generate_cached
    ds = CharDataset(("to be or not to be ") * 10, block_size=16)
    rng = np.random.default_rng(0)
    for arch, n_kv in (("gpt2", None), ("llama", None), ("llama", 2), ("gpt2", 1)):
        m = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=4, n_layers=2,
                block_size=16, seed=0, arch=arch, n_kv_heads=n_kv)
        x, y = ds.get_batch(4, rng)
        logits, loss = m.forward(x, y)
        assert logits.dtype == np.float32, (arch, n_kv, logits.dtype)
        assert np.asarray(loss).dtype == np.float32, (arch, n_kv)
        m.backward()
        bad = [p.shape for p, g in m.params_and_grads()
               if p.dtype != np.float32 or g.dtype != np.float32]
        assert not bad, (arch, n_kv, bad)
        generate_cached(m, ds, "to be ", 8, seed=0)
        for blk in m.blocks:
            caches = ([blk.attn._k_cache, blk.attn._v_cache] if n_kv
                      else [c for h in blk.attn.heads for c in (h._k_cache, h._v_cache)])
            assert all(c.dtype == np.float32 for c in caches), (arch, n_kv)

def test_swiglu_sigmoid_no_overflow():
    # regression: the sigmoid must not overflow on large-magnitude inputs
    from glassbox.model import SwiGLU
    rng = np.random.default_rng(0)
    ff = SwiGLU(8, rng)
    x = np.full((1, 2, 8), -60.0, dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        out = ff.forward(x)
    assert np.all(np.isfinite(out))


# ---------------------------------------------------------------------------
# Interpretability internals: summarize_head branches, glyphs, SVG structure
# (interpret.py is the demo/web-facing surface -- these asserts are the
#  high-value protection against a broken visualization shipping silently.)
# ---------------------------------------------------------------------------

def _raises(fn, exc=Exception):
    """Runner-compatible replacement for pytest.raises: returns True iff fn()
    raises an instance of `exc`. (No pytest dependency in the __main__ path.)"""
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def test_summarize_head_itself_first_and_mixed_branches():
    # ITSELF: a pure identity attention map -> every query looks at itself.
    T = 6
    itself = np.eye(T)
    s = summarize_head(itself)
    assert "ITSELF" in s, s
    # the reported fraction must clear the 0.6 threshold the branch uses
    assert "100%" in s

    # FIRST: all attention concentrated on column 0. (T must be large enough
    # that the i=1 row -- whose only options are {0,1} -- does not push the
    # PREVIOUS branch over 0.6 first; T=6 gives frac_prev=0.2.)
    first = np.zeros((T, T))
    first[:, 0] = 1.0
    assert "FIRST" in summarize_head(first)

    # MIXED fallback: a diffuse causal matrix whose argmax offsets are spread
    # across {0,1,2,3} so no single pattern (prev/self/first) exceeds 0.6.
    # NOTE: a *uniform* causal matrix does NOT land here -- np.argmax breaks
    # ties to index 0, so uniform rows read as FIRST. The spread must be real.
    Tm = 7
    mixed = np.zeros((Tm, Tm))
    argmax_col = {1: 1, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3}  # offsets 0,1,2,2,3,3
    for i in range(Tm):
        mixed[i, : i + 1] = 0.1                        # diffuse floor
        if i in argmax_col:
            mixed[i, argmax_col[i]] = 1.0              # a clear-but-varied peak
        mixed[i] /= mixed[i].sum()
    out = summarize_head(mixed)
    assert "mixed attention" in out, out
    assert "look-back" in out


def test_summarize_head_too_short_guard():
    # T < 2 cannot be characterized (there is no earlier token to look back to).
    assert summarize_head(np.ones((1, 1))) == "too short to characterize"
    assert summarize_head(np.zeros((0, 0))) == "too short to characterize"


def test_short_whitespace_glyphs_render_in_svg():
    # Whitespace tokens must render as visible glyphs, not blank cells:
    #   space -> open-box, newline -> return-arrow, tab -> right-arrow.
    from glassbox.interpret import _short
    assert _short(" ") == "␣"
    assert _short("\n") == "↵"
    assert _short("\t") == "→"
    assert _short("x") == "x"                     # ordinary chars pass through
    # and they must actually reach the rendered SVG
    svg = attention_svg(np.eye(3), [" ", "\n", "\t"], title="ws")
    assert "␣" in svg and "↵" in svg and "→" in svg


def test_heat_color_clamps_out_of_range_weights():
    from glassbox.interpret import _heat_color
    import re
    # weights outside [0,1] must clamp to the gamut endpoints, not produce
    # negative/overflowed rgb channels (which would be invalid SVG).
    assert _heat_color(-0.5) == _heat_color(0.0)   # below-range clamps to low end
    assert _heat_color(1.5) == _heat_color(1.0)    # above-range clamps to high end
    for w in (-0.5, 0.0, 0.37, 1.0, 1.5):
        m = re.fullmatch(r"rgb\((\d+),(\d+),(\d+)\)", _heat_color(w))
        assert m is not None, _heat_color(w)
        for chan in m.groups():
            assert 0 <= int(chan) <= 255


def test_attention_svg_cell_count_and_parses_as_xml():
    import xml.dom.minidom as MD
    rng = np.random.default_rng(0)
    T = 5
    att = np.tril(rng.random((T, T)))
    att /= att.sum(-1, keepdims=True)
    svg = attention_svg(att, list("hello"), title="grid")
    MD.parseString(svg)                             # well-formed XML
    # exactly one data cell (a <rect> carrying a <title>) per (query,key) pair
    assert svg.count("<title>") == T * T
    # T*T data cells + the 2 chrome rects (background fill + rounded border)
    assert svg.count("<rect") == T * T + 2


def test_attention_svg_is_wide_enough_for_its_title():
    import re
    # In 13 px bold monospace a character is about 7.8 px wide.
    title = "layer 0 · head 0: mixed attention (avg look-back 10.9 positions)"
    for length in (2, 15):
        svg = attention_svg(np.eye(length), ["a"] * length, title=title)
        assert int(re.search(r'width="(\d+)"', svg)[1]) >= 12 + 7.8 * len(title)


# ---------------------------------------------------------------------------
# attention_maps aggregation (MHA + GQA), for the visualization pipeline
# ---------------------------------------------------------------------------

def test_gpt_attention_maps_aggregation():
    V, B, T, n_heads, n_layers = 6, 2, 5, 4, 2
    m = GPT(vocab_size=V, d_model=16, n_heads=n_heads, n_layers=n_layers,
            block_size=8, seed=0)
    idx = np.random.default_rng(0).integers(0, V, size=(B, T))
    m.forward(idx)
    maps = m.attention_maps()
    assert len(maps) == n_layers
    for layer in maps:
        assert len(layer) == n_heads
        for head in layer:
            assert head.shape == (B, T, T)
    # Block.attention_maps() must agree with the head-level maps it delegates to.
    blk0 = m.blocks[0].attention_maps()
    assert len(blk0) == n_heads
    assert np.allclose(blk0[0], maps[0][0])


def test_gqa_attention_maps_are_per_query_head_causal_normalized():
    from glassbox.attention import GroupedQueryAttention
    rng = np.random.default_rng(0)
    B, T, C, n_heads, n_kv = 2, 5, 16, 4, 2
    gqa = GroupedQueryAttention(C, n_heads=n_heads, n_kv_heads=n_kv, rng=rng)
    x = np.random.default_rng(1).standard_normal((B, T, C)).astype(np.float32)
    gqa.forward(x)
    maps = gqa.attention_maps()
    # one map PER QUERY HEAD (not per KV head), matching the MHA interface
    assert len(maps) == n_heads
    for head in maps:
        assert head.shape == (B, T, T)
        assert np.allclose(head.sum(-1), 1.0, atol=1e-5)   # rows are distributions
        assert np.allclose(np.triu(head[0], 1), 0.0)       # causal (no future)


# ---------------------------------------------------------------------------
# Invalid configuration must fail loudly (try/except keeps the __main__ runner
# happy -- no pytest.raises).
# ---------------------------------------------------------------------------

def test_invalid_config_raises():
    from glassbox.model import _make_norm
    from glassbox.attention import MultiHeadAttention, GroupedQueryAttention
    from glassbox.rope import RoPE
    rng = np.random.default_rng(0)

    # unknown norm name -> ValueError, both via the factory and via GPT
    assert _raises(lambda: _make_norm("bogus", 8), ValueError)
    assert _raises(lambda: GPT(vocab_size=5, d_model=8, n_heads=2, n_layers=1,
                               block_size=8, norm="bogus"), ValueError)
    # d_model must divide evenly into heads
    assert _raises(lambda: MultiHeadAttention(8, 3, rng), AssertionError)
    # n_heads must be a multiple of n_kv_heads
    assert _raises(lambda: GroupedQueryAttention(8, n_heads=4, n_kv_heads=3, rng=rng),
                   AssertionError)
    # RoPE rotates dims in pairs, so dim must be even
    assert _raises(lambda: RoPE(7), AssertionError)


# ---------------------------------------------------------------------------
# Generation: determinism, temperature, edge-case prompts, past-window length
# ---------------------------------------------------------------------------

def _tiny_gen_setup():
    ds = CharDataset("to be or not to be that is the question ", block_size=8)
    m = GPT(vocab_size=ds.vocab_size, d_model=16, n_heads=2, n_layers=1,
            block_size=8, seed=0)
    return m, ds


def test_generate_determinism_and_temperature():
    m, ds = _tiny_gen_setup()
    # same seed -> byte-identical output (default_rng is genuinely reproducible)
    assert generate(m, ds, "to ", 40, seed=7) == generate(m, ds, "to ", 40, seed=7)
    # different seeds -> different samples. Over 40 draws from a high-entropy
    # untrained softmax, an identical sequence is astronomically unlikely.
    assert generate(m, ds, "to ", 40, seed=1) != generate(m, ds, "to ", 40, seed=2)
    # low (but non-zero) temperature stays finite and emits only valid chars.
    # NOTE: temperature=0.1 is "effectively greedy" but NOT seed-independent --
    # rng.choice still samples, so we assert reproducibility per-seed, not that
    # low temp collapses to a single deterministic string across seeds.
    low = generate(m, ds, "to ", 20, seed=3, temperature=0.1)
    assert len(low) == len("to ") + 20
    assert all(c in ds.stoi for c in low)
    assert low == generate(m, ds, "to ", 20, seed=3, temperature=0.1)


def test_generate_temperature_zero_is_greedy_and_deterministic():
    # temperature=0 == GREEDY decoding: generate()/generate_cached() take the
    # argmax deterministically instead of dividing by zero. Because greedy never
    # touches the rng, the output is fully deterministic AND seed-independent,
    # and must equal an independent argmax decode.
    from glassbox.data import generate_cached
    m, ds = _tiny_gen_setup()

    # two calls (same seed) agree, and the seed is irrelevant under greedy.
    a = generate(m, ds, "to ", 5, seed=0, temperature=0.0)
    assert a == generate(m, ds, "to ", 5, seed=0, temperature=0.0)
    assert a == generate(m, ds, "to ", 5, seed=999, temperature=0.0)

    # the cached path is greedy too and matches the slow path exactly.
    assert generate_cached(m, ds, "to ", 5, seed=0, temperature=0.0) == a

    # ...and it equals a hand-rolled argmax decode (proves it's genuine greedy).
    idx = list(ds.encode("to "))
    for _ in range(5):
        context = np.array(idx[-m.block_size:], dtype=np.int64)[None]
        logits, _ = m.forward(context)
        idx.append(int(np.argmax(logits[0, -1])))
    assert a == ds.decode(idx)


def test_generate_empty_and_single_token_prompts():
    from glassbox.data import generate_cached
    m, ds = _tiny_gen_setup()

    # EMPTY prompt: both paths raise the SAME clear error early -- a ValueError,
    # not two different accidental exceptions from deep in the sampling loop.
    assert _raises(lambda: generate(m, ds, "", 3, seed=0), ValueError)
    assert _raises(lambda: generate_cached(m, ds, "", 3, seed=0), ValueError)

    # SINGLE-token prompt: both succeed, agree, and length-out correctly.
    slow = generate(m, ds, "t", 4, seed=1)
    fast = generate_cached(m, ds, "t", 4, seed=1)
    assert len(slow) == 1 + 4
    assert len(fast) == 1 + 4
    assert slow == fast


def test_slow_generate_past_context_window():
    # Symmetric to test_long_generation_past_window_does_not_crash, but for the
    # NON-cached path: generate() crops to the last block_size tokens each step,
    # so it must run indefinitely past the window and still length-out exactly.
    m, ds = _tiny_gen_setup()                     # block_size == 8
    n_new = 50                                     # 50 >> 8
    out = generate(m, ds, "to ", n_new, seed=1, temperature=0.9)
    assert len(out) == len("to ") + n_new


# ---------------------------------------------------------------------------
# RoPE relative-position property and RMSNorm scaling property
# ---------------------------------------------------------------------------

def test_rope_dot_product_depends_only_on_relative_position():
    from glassbox.rope import RoPE
    rope = RoPE(8, max_seq=32)
    # cast the rotation tables to float64: they are built/stored as float32, and
    # the invariance only holds to ~1e-6 in double precision.
    rope.cos = rope.cos.astype(np.float64)
    rope.sin = rope.sin.astype(np.float64)
    rng = np.random.default_rng(0)
    q = rng.standard_normal(8)
    k = rng.standard_normal(8)

    def rotate(vec, pos):
        # apply() rotates row t by angle t; tile the vector down the T axis and
        # read row `pos` to get "vec rotated by absolute position pos".
        tiled = np.tile(vec, (pos + 1, 1))
        return rope.apply(tiled)[pos]

    # two (m,n) pairs with the SAME difference must give the same dot product...
    same_a = rotate(q, 2) @ rotate(k, 0)
    same_b = rotate(q, 5) @ rotate(k, 3)
    assert np.isclose(same_a, same_b, atol=1e-5)
    # ...and a different difference must give a different dot product (the
    # property is that it varies with (m-n), not that it is constant).
    diff = rotate(q, 4) @ rotate(k, 1)
    assert not np.isclose(same_a, diff, atol=1e-5)


def test_rmsnorm_scale_property_and_no_recentering():
    from glassbox.tensor_ops import RMSNorm, LayerNorm
    rng = np.random.default_rng(0)
    D = 16
    x = rng.standard_normal((4, D)) * 3.0          # O(1)+ magnitude so ms >> eps

    rms = RMSNorm(D)                               # default gamma == ones
    y = rms.forward(x)
    # with gamma=1 the RMS of the output along the last axis is ~1 by definition
    out_rms = np.sqrt(np.mean(y * y, axis=-1))
    assert np.allclose(out_rms, 1.0, atol=1e-3)

    # UNLIKE LayerNorm, RMSNorm does NOT re-center: a constant-offset input keeps
    # a non-zero mean (RMSNorm only re-scales). LayerNorm maps it to ~zero.
    const = np.full((1, D), 2.0)
    rms_mean = np.mean(RMSNorm(D).forward(const), axis=-1)
    ln_mean = np.mean(LayerNorm(D).forward(const), axis=-1)
    assert np.abs(rms_mean).min() > 0.5            # RMSNorm: clearly non-zero mean
    assert np.allclose(ln_mean, 0.0, atol=1e-5)    # LayerNorm: centered to zero


def test_initial_loss_claim_across_ten_seeds():
    # docs/gradients.md: the dashboard's Llama preset starts near ln(vocab), a uniform
    # guess, and the GPT-2 preset usually starts higher. Same first batch as
    # the dashboard, model seeds 0 to 9.
    import math
    from glassbox.web import SAMPLE_TEXT
    ds = CharDataset(SAMPLE_TEXT, block_size=32)
    x, y = ds.get_batch(16, np.random.default_rng(0))

    def first_loss(arch, seed):
        model = GPT(vocab_size=ds.vocab_size, d_model=64, n_heads=4, n_layers=2,
                    block_size=32, seed=seed, arch=arch)
        return float(model.forward(x, y)[1])

    llama = [first_loss("llama", s) for s in range(10)]
    gpt2 = [first_loss("gpt2", s) for s in range(10)]
    uniform = math.log(ds.vocab_size)
    assert max(abs(l - uniform) for l in llama) < 0.06, llama
    higher = [s for s in range(10) if gpt2[s] > llama[s]]
    assert higher == [0, 1, 2, 3, 5, 6, 7, 8, 9], (llama, gpt2)


# --------------------------------------------------------------------------
# BPEDataset: byte-level BPE tokens behind CharDataset's interface
# --------------------------------------------------------------------------

_BPE_TEXT = ("the cat sat on the mat. the dog sat on the log. "
             "then the cat and the dog sat together on the mat. ") * 20


def test_bpe_dataset_roundtrips_training_and_unseen_text():
    ds = BPEDataset(_BPE_TEXT, block_size=16, vocab_size=300)
    assert ds.decode(ds.data) == _BPE_TEXT
    # byte-level: text the tokenizer never saw, in any script, still round-trips
    for s in ["a dog on a log", "caf\u00e9 \u6771\u4eac \U0001F600", "pass\u200bword", ""]:
        assert ds.decode(ds.encode(s)) == s


def test_bpe_dataset_compresses_and_honors_vocab_size():
    ds = BPEDataset(_BPE_TEXT, block_size=16, vocab_size=300)
    # at most 300: training stops early once no pair is left to merge
    assert 256 < ds.vocab_size <= 300
    assert int(ds.data.max()) < ds.vocab_size
    assert len(ds.data) < len(_BPE_TEXT) / 2      # merges learned on repetitive text


def test_bpe_dataset_heldout_split_reuses_the_training_tokenizer():
    train_ds = BPEDataset(_BPE_TEXT, block_size=16, vocab_size=300)
    held = "the dog and the cat sat on the log."
    held_ds = BPEDataset(held, block_size=16, tokenizer=train_ds.tokenizer)
    assert held_ds.tokenizer is train_ds.tokenizer
    assert held_ds.vocab_size == train_ds.vocab_size
    assert np.array_equal(held_ds.data, train_ds.encode(held))
    assert held_ds.decode(held_ds.data) == held
    import glassbox
    assert glassbox.BPEDataset is BPEDataset      # part of the public API


def test_too_little_data_for_the_block_size_says_so():
    # BPE packs about two characters per token, so a text that's long enough
    # as characters can be too short as tokens
    for ds in (CharDataset("abcdefgh" * 4, block_size=31),
               BPEDataset("abab " * 20, block_size=64, vocab_size=260)):
        try:
            ds.get_batch(4, np.random.default_rng(0))
        except ValueError as e:
            assert "block_size" in str(e) and str(len(ds.data)) in str(e)
        else:
            raise AssertionError("expected a ValueError naming the sizes")


class _MakesAFolder:
    """Unpickling one of these runs os.mkdir(path)."""
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


def test_loading_a_tokenizer_refuses_pickled_data():
    from glassbox.bpe import BPETokenizer
    with tempfile.TemporaryDirectory() as d:
        ran, path = os.path.join(d, "the pickle ran"), os.path.join(d, "tokenizer.json")
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):   # 0 is plain ASCII, the rest binary
            data = pickle.dumps(_MakesAFolder(ran), protocol)
            with open(path, "wb") as f:
                f.write(data)
            assert _raises(lambda: BPETokenizer.load(path), ValueError)
            assert not os.path.exists(ran)
            pickle.loads(data)   # the file is a real trap: unpickling it does run it
            os.rmdir(ran)


def test_bpe_dataset_batches_are_shifted_windows_a_model_can_train_on():
    ds = BPEDataset(_BPE_TEXT, block_size=16, vocab_size=300)
    x, y = ds.get_batch(4, np.random.default_rng(0))
    assert x.shape == y.shape == (4, 16)
    assert np.array_equal(x[:, 1:], y[:, :-1])
    model = GPT(vocab_size=ds.vocab_size, d_model=32, n_heads=2, n_layers=1,
                block_size=16, seed=0)
    hist = train(model, ds, steps=60, batch_size=8, lr=3e-3, log_every=1000)
    assert hist[-1] < 0.7 * hist[0]



# --------------------------------------------------------------------------
# Linear probes on the residual stream
# --------------------------------------------------------------------------

def test_residual_stream_has_one_state_per_depth_and_ends_at_the_logits():
    from glassbox import residual_stream
    x = np.random.default_rng(0).integers(0, 20, size=(3, 12))
    for arch in ("gpt2", "llama"):
        model = GPT(vocab_size=20, d_model=16, n_heads=2, n_layers=3, block_size=12,
                    seed=1, arch=arch)
        states = residual_stream(model, x)
        assert len(states) == 4 and all(s.shape == (3, 12, 16) for s in states)
        assert np.allclose(states[0], model.tok_emb[x]
                           + (model.pos_emb[:12][None] if model.pos_emb is not None else 0))
        logits, _ = model.forward(x)
        head_in = model.ln_f.forward(states[-1])
        assert np.allclose(head_in @ model._out_weight(), logits, atol=1e-5)


def test_linear_probe_finds_a_linear_label_and_not_a_shuffled_one():
    from glassbox import fit_linear_probe, probe_predict
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4000, 8)) * np.arange(1, 9) + 3.0   # unscaled, off-centre
    y = (x @ np.array([1, -2, 0, 0, 0.5, 0, 0, 0]) > 3.0).astype(np.int64)
    train_x, test_x, train_y, test_y = x[:2000], x[2000:], y[:2000], y[2000:]
    probe = fit_linear_probe(train_x, train_y)
    assert (probe_predict(probe, test_x) == test_y).mean() > 0.98
    again = fit_linear_probe(train_x, train_y)
    assert np.array_equal(again["w"], probe["w"])                 # deterministic
    shuffled = fit_linear_probe(train_x, rng.permutation(train_y))
    majority = max(test_y.mean(), 1 - test_y.mean())
    assert (probe_predict(shuffled, test_x) == test_y).mean() < majority + 0.03
    separable = fit_linear_probe(train_x, (train_x[:, 0] > 3.0).astype(np.int64))
    assert np.all(np.isfinite(separable["w"]))                    # ridge keeps it finite
    with warnings.catch_warnings():
        warnings.simplefilter("error")                            # a converged fit is quiet
        fit_linear_probe(train_x, train_y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit_linear_probe(train_x, train_y, max_iters=1)           # one step can't settle
    assert [w.category for w in caught] == [RuntimeWarning]


def test_probe_experiment_helpers():
    from experiments import probe_layers as pl
    ids = np.arange(1000)
    x, y = pl.held_out_windows(ids, 10, 5)
    assert x.shape == y.shape == (5, 10) and np.array_equal(y, x + 1)
    assert x[0, 0] == 0 and x[-1, 0] == 980                 # spread over the whole range
    assert len(set(x[:, 0])) == 5 and np.all(np.diff(x[:, 0]) >= 10)   # no overlap
    mapping = pl.control_task_mapping(10_000, 0.2, np.random.default_rng(0))
    assert set(mapping) == {0, 1} and abs(mapping.mean() - 0.2) < 0.02
    cur = np.array([0, 0, 0, 1, 1, 2])
    lab = np.array([1, 1, 0, 0, 0, 1])
    # character 0 -> 1 (2 of 3), 1 -> 0, 2 -> 1; character 3 unseen -> overall majority (1)
    assert pl.lookup_accuracy(cur, lab, np.array([0, 1, 2, 3]), np.array([1, 0, 0, 1])) == 0.75
    # a tie, for a seen character and for the overall fallback, goes to 1
    assert pl.lookup_accuracy(np.array([4, 4]), np.array([1, 0]),
                              np.array([4, 5]), np.array([1, 1])) == 1.0


def test_probe_experiment_runs_end_to_end_on_a_small_text():
    from experiments import probe_layers as pl
    from glassbox.web import SAMPLE_TEXT
    ds = CharDataset(SAMPLE_TEXT, pl.BLOCK)
    ids = ds.data
    half = len(ids) // 2
    split = (pl.held_out_windows(ids[:half], pl.BLOCK, 20),
             pl.held_out_windows(ids[half:], pl.BLOCK, 20))
    out = pl.run_seed(ds, ids, split, seed=0, steps=5,
                      model_kwargs=dict(d_model=16, n_heads=2, n_layers=2))
    assert sorted(out) == ["control", "shuffled", "trained", "untrained"]
    assert all(len(v) == 3 and all(0.0 <= a <= 1.0 for a in v) for v in out.values())
    test_label = np.isin(split[1][1], pl.whitespace_ids(ds)).reshape(-1)
    majority = max(test_label.mean(), 1 - test_label.mean())
    assert all(a <= majority + 0.05 for a in out["shuffled"])  # nothing real to learn
    assert "| embeddings |" in pl.table([out], 2) and "| after block 2 |" in pl.table([out], 2)
    labels = pl.probe_labels(ds, split, np.random.default_rng(0))
    real_fit, real_test = labels["whitespace"]
    shuffled_fit, shuffled_test = labels["shuffled"]
    assert np.array_equal(np.sort(shuffled_fit), np.sort(real_fit))   # same labels...
    assert not np.array_equal(shuffled_fit, real_fit)                 # ...in another order
    assert np.array_equal(shuffled_test, real_test)                   # scored on the real task
    control_fit, _ = labels["control"]
    chars = split[0][0].reshape(-1)
    assert all(len(set(control_fit[chars == c])) == 1 for c in set(chars))  # one label per character


# ---------------------------------------------------------------------------
# The claims in docs/tests.md
# ---------------------------------------------------------------------------

def test_every_claim_names_a_test_that_exists():
    import claims
    assert claims.main() == 0
    table = "| Claim | Test |\n| --- | --- |\n"
    check = lambda rows: claims.problems(table + rows, {"test_real"})
    assert check("| It works | `test_real` |\n") == []
    assert check("| It works | `test_real`, `test_gone` |\n") == ["test_gone doesn't exist: It works"]
    assert check("| It works | see the tests |\n") == ["no test: It works"]
    assert check("| It works |\n") == ["no test: It works"]
    assert check("") == ["there's no table headed Claim and Test"]
    # a row after the table ends belongs to another table
    assert check("| It works | `test_real` |\n\n| Other | `test_gone` |\n") == []


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} tests passed.")
