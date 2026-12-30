"""Checks glassbox against PyTorch, layer by layer, with Hugging Face's GPT-2 and Llama.

    pip install torch transformers
    python tests/against_pytorch.py          small models with random weights, seconds
    python tests/against_pytorch.py --gpt2   the published GPT-2 too, 548 MB, minutes

Both sides get the same weights and the same tokens. Then it compares what every layer
passes on, the attention weights, the logits, the loss, the gradient of every weight and
the logits that come out of the KV cache. PyTorch works its gradients out by itself, so
agreeing with it doesn't depend on any formula written here.

Each line gives the largest difference anywhere in an array, divided by the array's
typical size (its root mean square). It exits with 1 if one is over its limit.

The limits. In 64-bit numbers rounding is about 1e-16 a step, so a wrong formula would
stand out: the limit is 1e-9. Llama's rotary angles are always in 32 bits, here and there,
and so are Hugging Face's norms and softmax for it. For this test both are made to use 64.
The published GPT-2 has far more numbers to add up, and a few of its gradients are far larger
than the rest, so its limit is 1e-8. It's also compared in 32-bit numbers, as people run it.
There a difference can be rounding, so it has no limit. The last lines show how far each
program's own numbers move between 32 and 64 bits, to compare with how far apart the two
programs are.
"""

import argparse
import pathlib
import resource
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from glassbox import GPT, generate_cached, rope
from glassbox.gpt2 import fetch_weights, load_gpt2
from glassbox.gpt2_tokens import GPT2Tokenizer, fetch_merges


class Wider:
    """A library whose 32-bit type is its 64-bit one. A module that gets this as its `torch`
    or `np` runs the code it always runs, without rounding to 32 bits on the way."""

    def __init__(self, library):
        self.library, self.float, self.float32 = library, library.float64, library.float64

    def __getattr__(self, name):
        return getattr(self.library, name)


class Comparison:
    """Keeps the largest difference seen under each name, until `report` prints them."""

    def __init__(self, limit=np.inf):
        self.limit, self.worst, self.where = limit, {}, {}

    def same(self, name, ours, theirs, where=""):
        theirs = theirs.detach().numpy() if isinstance(theirs, torch.Tensor) else np.asarray(theirs)
        if np.shape(ours) != theirs.shape:
            raise ValueError(f"{name}: {np.shape(ours)} here, {theirs.shape} there")
        difference = float(np.max(np.abs(ours - theirs)))
        size = float(np.sqrt(np.mean(np.square(theirs, dtype=np.float64))))
        relative = difference / size if size else difference
        worst = self.worst.get(name, -1.0)
        if not (relative <= worst or np.isnan(worst)):      # a NaN stays, so that it fails
            self.worst[name], self.where[name] = relative, where

    def report(self, title):
        print(title)
        failed = [name for name, worst in self.worst.items() if not worst <= self.limit]
        for name, worst in self.worst.items():
            verdict = "FAIL" if name in failed else "    " if self.limit == np.inf else "same"
            where = f", most in {self.where[name]}" if self.where[name] else ""
            print(f"  {verdict}  {worst:8.1e}  {name}{where}")
        sys.stdout.flush()
        return [f"{title}: {name}" for name in failed]


def run_theirs(model, idx, targets):
    """What every layer passes on, the projections GPT-2's layers make first, the final
    norm's output, the attention weights, the logits and the loss, with the gradients left
    on the model."""
    inner = model.transformer if hasattr(model, "transformer") else model.model
    layers = inner.h if hasattr(inner, "h") else inner.layers
    states, projections, final = [], [], []

    def keep(where):
        return lambda _, __, out: where.append((out[0] if isinstance(out, tuple) else out).detach())

    hooks = [layer.register_forward_hook(keep(states)) for layer in layers]
    hooks += [layer.attn.c_attn.register_forward_hook(keep(projections))
              for layer in layers if hasattr(layer, "attn")]
    hooks.append((inner.ln_f if hasattr(inner, "ln_f") else inner.norm).register_forward_hook(keep(final)))
    model.zero_grad()
    out = model(torch.from_numpy(idx), output_hidden_states=True, output_attentions=True,
                use_cache=False)
    for hook in hooks:
        hook.remove()
    loss = torch.nn.functional.cross_entropy(out.logits.flatten(0, 1),
                                             torch.from_numpy(targets).flatten())
    loss.backward()
    return [out.hidden_states[0], *states], projections, final[0], out.attentions, out.logits, loss


def compare_run(compare, ours, theirs, idx, targets, gradients):
    """Compares one batch and returns the numbers of both programs that `compare_widths` needs:
    {name: (ours, theirs)}."""
    states, projections, final, attention, logits, loss = run_theirs(theirs, idx, targets)
    our_logits, our_loss = ours.forward(idx, targets)
    ours.backward()
    compare.same("the embeddings", ours.residuals[0], states[0])
    for i, (a, b) in enumerate(zip(ours.residuals[1:], states[1:], strict=True), start=1):
        compare.same(f"after layer {i} of {len(ours.blocks)}", a, b)
    if projections:
        # A key's bias moves all of a query's scores by the same amount, which the softmax
        # cancels. Nothing later would show that it's wrong.
        for block, b in zip(ours.blocks, projections, strict=True):
            mine = [getattr(head, name) for name in "qkv" for head in block.attn.heads]
            compare.same("queries, keys and values, every layer", np.concatenate(mine, axis=-1), b)
    compare.same("after the final norm", ours.x_final, final)
    for maps, b in zip(ours.attention_maps(), attention, strict=True):
        for head, attended in enumerate(maps):
            compare.same("attention weights, every layer", attended, b[:, head])
    compare.same("logits", our_logits, logits)
    compare.same("loss", our_loss, loss)

    n = sum(p.numel() for p in theirs.parameters())
    pairs = gradients(ours, theirs)
    if not n == sum(a.size for a, _ in pairs.values()) == sum(w.size for w, _ in ours.params_and_grads()):
        raise ValueError("a weight is left out, here or in params_and_grads")
    for name, (a, b) in pairs.items():
        compare.same(f"gradients of all {n:,} weights", a, b, name)

    ours.reset_cache()
    for t in range(idx.shape[1]):
        compare.same("logits through the KV cache", ours.forward_cached(idx[:, t:t + 1], t),
                     logits[:, t:t + 1])
    return {"the logits": (our_logits, logits.detach()), **pairs}


def gpt2_gradients(ours, theirs):
    """{name: (our gradient, PyTorch's)} for every weight, with ours put together the way
    GPT-2 stores them."""
    their = theirs.transformer
    pairs = {"the token embedding": (ours.dtok, their.wte.weight.grad),
             "the position embedding": (ours.dpos, their.wpe.weight.grad),
             "the final norm's scale": (ours.dgf, their.ln_f.weight.grad),
             "the final norm's shift": (ours.dbf, their.ln_f.bias.grad)}
    for at, (block, layer) in enumerate(zip(ours.blocks, their.h), start=1):
        heads, ff, mine = block.attn.heads, block.ff, {}
        for tag, name, norm in (("ln1", "first norm", layer.ln_1), ("ln2", "second norm", layer.ln_2)):
            (_, dgamma), (_, dbeta) = block._norm_grads[tag]
            mine |= {f"{name}'s scale": (dgamma, norm.weight.grad), f"{name}'s shift": (dbeta, norm.bias.grad)}
        for name, what, theirs_part in zip(("dWq", "dWk", "dWv"), ("query", "key", "value"),
                                           layer.attn.c_attn.weight.grad.chunk(3, dim=1), strict=True):
            mine[f"{what} weights"] = np.concatenate([getattr(h, name) for h in heads], axis=1), theirs_part
        # together, because the keys' gradient is zero except for rounding
        biases = [getattr(head, name) for name in ("dbq", "dbk", "dbv") for head in heads]
        mine |= {"query, key and value biases": (np.concatenate(biases), layer.attn.c_attn.bias.grad),
                 "attention output's weights": (block.attn.dWo, layer.attn.c_proj.weight.grad),
                 "attention output's biases": (block.attn.dbo, layer.attn.c_proj.bias.grad),
                 "feed-forward's first weights": (ff.dW1, layer.mlp.c_fc.weight.grad),
                 "feed-forward's first biases": (ff.db1, layer.mlp.c_fc.bias.grad),
                 "feed-forward's second weights": (ff.dW2, layer.mlp.c_proj.weight.grad),
                 "feed-forward's second biases": (ff.db2, layer.mlp.c_proj.bias.grad)}
        pairs |= {f"layer {at}'s {name}": pair for name, pair in mine.items()}
    return pairs


def random_gpt2(folder):
    config = GPT2Config(vocab_size=101, n_embd=48, n_layer=3, n_head=4, n_positions=24,
                        bos_token_id=None, eos_token_id=None, attn_implementation="eager")
    theirs = GPT2LMHeadModel(config).double().eval()
    # New biases are zero, and new weights small. Random ones test every term.
    with torch.no_grad():
        for p in theirs.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    theirs.save_pretrained(folder)
    return load_gpt2(folder / "model.safetensors", n_heads=4), theirs


def _turned(columns, head_dim):
    """glassbox rotates columns 0 and 1 together, then 2 and 3. Hugging Face pairs column
    0 with the one half a head further on. This puts a head's columns in our order."""
    order = np.arange(head_dim).reshape(2, -1).T.ravel()
    return columns.reshape(len(columns), -1, head_dim)[:, :, order].reshape(columns.shape)


def llama_weights(theirs, of):
    """[(owner's place in our model, array)] with `of` picking a weight or its gradient."""
    hd = theirs.config.hidden_size // theirs.config.num_attention_heads
    layers = []
    for layer in theirs.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        layers.append({
            "ln1": of(layer.input_layernorm.weight), "ln2": of(layer.post_attention_layernorm.weight),
            "Wq": _turned(of(attn.q_proj.weight).T, hd), "Wk": _turned(of(attn.k_proj.weight).T, hd),
            "Wv": of(attn.v_proj.weight).T, "Wo": of(attn.o_proj.weight).T,
            "Wg": of(mlp.gate_proj.weight).T, "Wu": of(mlp.up_proj.weight).T,
            "Wd": of(mlp.down_proj.weight).T})
    return of(theirs.model.embed_tokens.weight), of(theirs.model.norm.weight), layers


def random_llama(kv_heads):
    d, heads = 48, 4
    config = LlamaConfig(vocab_size=101, hidden_size=d, intermediate_size=2 * 4 * d // 3,
                         num_hidden_layers=3, num_attention_heads=heads, num_key_value_heads=kv_heads,
                         max_position_embeddings=24, rms_norm_eps=1e-5, tie_word_embeddings=True,
                         bos_token_id=None, eos_token_id=None, attn_implementation="eager")
    theirs = LlamaForCausalLM(config).double().eval()
    with torch.no_grad():
        for p in theirs.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
    ours = GPT(101, d_model=d, n_heads=heads, n_layers=3, block_size=24, arch="llama", n_kv_heads=kv_heads)
    ours.tok_emb, ours.ln_f.gamma, layers = llama_weights(theirs, lambda p: p.detach().numpy().copy())
    for block, w in zip(ours.blocks, layers):
        block.ln1.gamma, block.ln2.gamma = w["ln1"], w["ln2"]
        block.ff.Wg, block.ff.Wu, block.ff.Wd = w["Wg"], w["Wu"], w["Wd"]
        block.attn.Wo = w["Wo"]
        if kv_heads != heads:
            block.attn.Wq, block.attn.Wk, block.attn.Wv = w["Wq"], w["Wk"], w["Wv"]
        else:
            for name in ("Wq", "Wk", "Wv"):
                for head, part in zip(block.attn.heads, np.split(w[name], heads, axis=1)):
                    setattr(head, name, part)
    return ours, theirs


def llama_gradients(ours, theirs):
    dtok, dgf, layers = llama_weights(theirs, lambda p: p.grad.numpy())
    pairs = {"the token embedding": (ours.dtok, dtok), "the final norm's scale": (ours.dgf, dgf)}
    for at, (block, w) in enumerate(zip(ours.blocks, layers), start=1):
        attn, ff = block.attn, block.ff
        mine = {"ln1": block._norm_grads["ln1"][0][1], "ln2": block._norm_grads["ln2"][0][1],
                "Wo": attn.dWo, "Wg": ff.dWg, "Wu": ff.dWu, "Wd": ff.dWd}
        for name in ("Wq", "Wk", "Wv"):
            mine[name] = (np.concatenate([getattr(h, "d" + name) for h in attn.heads], axis=1)
                          if hasattr(attn, "heads") else getattr(attn, "d" + name))
        pairs |= {f"layer {at}'s {name}": (gradient, w[name]) for name, gradient in mine.items()}
    return pairs


def compare_random(folder):
    modeling_llama.torch, rope.np = Wider(torch), Wider(np)
    kinds = [("GPT-2", lambda: random_gpt2(folder), gpt2_gradients)]
    for kv_heads, name in ((4, "a key and value head for each query head"), (2, "two that share"),
                           (1, "one for all")):
        kinds.append((f"Llama, {name}", lambda n=kv_heads: random_llama(n), llama_gradients))
    failed = []
    for name, build, gradients in kinds:
        compare = Comparison(1e-9)
        for seed, length in enumerate((24, 24, 24, 7, 1)):
            torch.manual_seed(seed)
            idx, targets = np.random.default_rng(seed).integers(0, 101, size=(2, 3, length))
            compare_run(compare, *build(), idx, targets, gradients)
        failed += compare.report(f"{name}, five sets of random weights, 64-bit")
    return failed


def texts():
    """1,025 tokens or more of different kinds of text: every token but the last is read,
    and every one but the first is what should have come next."""
    concepts = sorted((ROOT / "docs" / "concepts").glob("*.md"))
    return {
        "English": "".join(path.read_text(encoding="utf-8") for path in concepts),
        "code": (ROOT / "glassbox" / "attention.py").read_text(encoding="utf-8"),
        "other languages": "El perro duerme en la cocina. 猫は窓のそばで眠っています。 "
                           "Кот спит у окна. " * 40,
    }


def compare_published(folder):
    tokenizer = GPT2Tokenizer.load(fetch_merges(folder / "merges.bpe"))
    published = fetch_weights(folder / "model.safetensors")
    # Hugging Face reads a folder with this very file in it, so both sides have the same bytes.
    GPT2Config().save_pretrained(folder)
    failed, narrow = [], {}
    # All of the 1,024 tokens it can read, and half in 64 bits, which takes 8 GB as it is
    for dtype, lengths, limit in ((torch.float32, (1024, 512), np.inf), (torch.float64, (512,), 1e-8)):
        bits = f"{str(dtype)[-2:]}-bit"
        theirs = GPT2LMHeadModel.from_pretrained(folder, dtype=dtype, attn_implementation="eager").eval()
        path = published
        if dtype == torch.float64:
            wide = folder / "wide"
            theirs.save_pretrained(wide)
            path = wide / "model.safetensors"
        ours = load_gpt2(path)
        failed += compare_writing(tokenizer, ours, theirs, bits)
        for length in lengths:
            for name, text in texts().items():
                ids = np.array(tokenizer.encode(text)[:length + 1])
                if len(ids) <= length:
                    raise ValueError(f"the text for {name} is too short")
                compare = Comparison(limit)
                numbers = compare_run(compare, ours, theirs, ids[None, :-1], ids[None, 1:], gpt2_gradients)
                failed += compare.report(f"the published GPT-2, {length:,} tokens of {name}, {bits}")
                if name == "English" and length == 512:
                    if dtype == torch.float32:
                        narrow = {key: (np.copy(a), b.clone()) for key, (a, b) in numbers.items()}
                    else:
                        compare_widths(narrow, numbers)
                        narrow.clear()
                del numbers
        del ours, theirs
    return failed


def compare_widths(narrow, wide):
    """How far each program's own numbers move when it rounds to 32 bits instead of 64, next
    to how far apart the two programs are in 32 bits. The largest of the 12 layers for each
    kind of weight."""
    columns = {name: Comparison() for name in ("glassbox moves", "PyTorch moves", "apart in 32 bits")}
    for name, (ours, theirs) in narrow.items():
        kind = name.split("'s ", 1)[1] if name.startswith("layer ") else name
        for compare, a, b in zip(columns.values(), (ours, theirs.numpy(), ours),
                                 (wide[name][0], wide[name][1], theirs), strict=True):
            compare.same(kind, a, b)
    print("512 tokens of English, between 32 and 64 bits: " + ", ".join(columns))
    for kind in columns["glassbox moves"].worst:
        print("        " + "  ".join(f"{compare.worst[kind]:8.1e}" for compare in columns.values()) + f"  {kind}")
    sys.stdout.flush()


def compare_writing(tokenizer, ours, theirs, bits):
    """Both take the likeliest token, 100 times. The two best can be so close that rounding
    decides, so where they part, say how close they were."""
    print(f"the published GPT-2, writing 100 tokens after each prompt, {bits}")
    as_ids = SimpleNamespace(encode=list, decode=list)      # generate_cached, without the text
    failed = []
    for prompt in ("The three laws of robotics are", "Once upon a time", "import numpy as np\n",
                   "In 1969, the first person to walk on", "La capital de Francia es"):
        start = tokenizer.encode(prompt)
        out = theirs.generate(torch.tensor([start]), max_new_tokens=100, do_sample=False,
                              pad_token_id=50256, eos_token_id=None)[0].tolist()
        mine = generate_cached(ours, as_ids, start, 100, temperature=0)
        same = mine == out and len(mine) == len(start) + 100
        print(f"  {'same' if same else 'FAIL'}  {prompt!r} ... {tokenizer.decode(mine)[-60:]!r}")
        if not same:
            failed.append(f"writing after {prompt!r}, {bits}")
            at = next((i for i, (a, b) in enumerate(zip(mine, out)) if a != b), min(len(mine), len(out)))
            best = np.sort(ours.forward(np.array([out[:at]]))[0][0, -1])[-2:]
            print(f"        they part at token {at}, where our two best logits are {best}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpt2", action="store_true", help="compare the published GPT-2 as well")
    args = parser.parse_args()
    transformers.utils.logging.disable_progress_bar()
    print(f"PyTorch {torch.__version__}, transformers {transformers.__version__}, NumPy {np.__version__}")
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        failed = compare_random(folder)
        if args.gpt2:
            real = folder / "published"
            real.mkdir()
            failed += compare_published(real)
    # in bytes on a Mac and in kilobytes on Linux
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print(f"most memory used: {peak / 1e9:.1f} GB")
    print("\n".join(["these don't agree:", *failed]) if failed else "everything agrees")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
