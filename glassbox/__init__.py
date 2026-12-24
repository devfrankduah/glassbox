"""
Glassbox -- a transformer built from scratch in NumPy, with every gradient
hand-written and verified, its internals made visible, and both a GPT-2-style
and a modern Llama-style architecture you can toggle between.

No PyTorch, no autograd. Forward AND backward for attention, LayerNorm/RMSNorm,
GELU/SwiGLU, RoPE, softmax and cross-entropy are hand-written and gradient-
checked. It trains on a CPU, generates with a KV-cache, and its attention can be
visualized to show what each head learned.

Quick start:

    from glassbox import GPT, CharDataset, train, generate
    text = "to be or not to be that is the question " * 40
    ds = CharDataset(text, block_size=32)
    # GPT-2 style:  arch="gpt2"  |  modern Llama style:  arch="llama"
    model = GPT(vocab_size=ds.vocab_size, d_model=64, n_heads=4, n_layers=2,
                block_size=32, arch="llama")
    train(model, ds, steps=300)
    print(generate(model, ds, text[:8], 200))   # a prompt from the text's own characters

Prove the gradients are correct:  from glassbox import run_all_checks; run_all_checks()
Explore in the browser:           python -m glassbox.web
"""

from .tensor_ops import Matmul, Bias, Softmax, LayerNorm, RMSNorm, GELU, CrossEntropy
from .rope import RoPE
from .attention import SelfAttentionHead, MultiHeadAttention, GroupedQueryAttention, causal_mask
from .model import GPT, Block, FeedForward, SwiGLU
from .optimizer import Adam
from .data import BPEDataset, CharDataset, train, generate, generate_cached
from .bpe import BPETokenizer
from .interpret import (attention_svg, summarize_head, residual_stream,
                        fit_linear_probe, probe_predict)

__version__ = "0.3.0"

__all__ = [
    "Matmul", "Bias", "Softmax", "LayerNorm", "RMSNorm", "GELU", "CrossEntropy",
    "RoPE",
    "SelfAttentionHead", "MultiHeadAttention", "GroupedQueryAttention", "causal_mask",
    "GPT", "Block", "FeedForward", "SwiGLU",
    "Adam",
    "BPEDataset", "BPETokenizer", "CharDataset", "train", "generate", "generate_cached",
    "run_all_checks", "numerical_grad", "rel_error",
    "attention_svg", "summarize_head",
    "residual_stream", "fit_linear_probe", "probe_predict",
]


def __getattr__(name: str):
    # The gradient checker's names load on first use. Importing them above would
    # load glassbox.gradcheck before `python -m glassbox.gradcheck` runs it, and
    # Python warns about that on every run.
    if name in ("gradcheck", "run_all_checks", "numerical_grad", "rel_error"):
        # `from . import gradcheck` would look the name up here again, and recurse
        from importlib import import_module
        gradcheck = import_module(".gradcheck", __name__)
        return gradcheck if name == "gradcheck" else getattr(gradcheck, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, "gradcheck"})
