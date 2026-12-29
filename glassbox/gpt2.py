"""
gpt2.py -- run OpenAI's GPT-2 with the transformer in this repository.

    python -m glassbox.gpt2 "The three laws of robotics are"

downloads the smallest GPT-2 the first time (548 MB, 124 million numbers), checks it,
and continues the text. Nothing else is involved: the tokens come from cleave's code
(gpt2_tokens.py and bpe.py) and the arithmetic is model.py's.

HOW THE PUBLISHED WEIGHTS FIT THIS MODEL
----------------------------------------
The architecture is `GPT(arch="gpt2")` with two differences. The token embedding is
also the output projection (`tie_weights`), and attention adds a constant vector after
each projection (`attn_bias`). The file also stores three things in one that are kept
apart here:

    h.0.attn.c_attn.weight   (768, 2304)   Q, K and V side by side, 768 columns each,
                                           and in each of them 12 heads of 64 columns

so head 2's Wk is columns 768 + 128 to 768 + 192.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import urllib.request

import numpy as np

from .data import BPEDataset, generate_cached
from .gpt2_tokens import GPT2Tokenizer, fetch_merges
from .model import GPT

WEIGHTS_URL = ("https://huggingface.co/openai-community/gpt2/resolve/"
               "607a30d783dfa663caf39e06633721c8d4cfcd7e/model.safetensors")
WEIGHTS_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
FOLDER = "glassbox_out/gpt2"
_DTYPES = {"F32": np.float32, "F64": np.float64, "BOOL": np.bool_, "U8": np.uint8}


def read_safetensors(path):
    """{name: array} for a .safetensors file. The format is 8 bytes that give the length
    of a JSON header, the header with each array's type, shape and place, and then the
    numbers themselves. Nothing in it can run, unlike a pickle."""
    with open(path, "rb") as f:
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    header.pop("__metadata__", None)
    unknown = {entry["dtype"] for entry in header.values()} - _DTYPES.keys()
    if unknown:
        raise ValueError(f"{path} has numbers of a type this can't read: {', '.join(sorted(unknown))}")
    data = np.memmap(path, mode="r", offset=8 + length)      # read from disk as it's used
    return {name: data[slice(*entry["data_offsets"])].view(_DTYPES[entry["dtype"]])
            .reshape(entry["shape"]) for name, entry in header.items()}


def load_gpt2(path, n_heads=None):
    """A GPT with the weights of a GPT-2 checkpoint in the safetensors format. Every
    published size has heads of 64 numbers, so `n_heads` is only for other ones."""
    # Some files put the model's name first, and older ones store the causal mask too.
    left = {name.removeprefix("transformer."): array
            for name, array in read_safetensors(path).items()
            if not name.endswith((".attn.bias", ".attn.masked_bias"))}

    def take(name):
        return np.array(left.pop(name))

    tokens, positions = take("wte.weight"), take("wpe.weight")
    n_layers = sum(name.endswith(".attn.c_attn.weight") for name in left)
    model = GPT(*tokens.shape, n_heads=n_heads or tokens.shape[1] // 64, n_layers=n_layers,
                block_size=len(positions), attn_bias=True, tie_weights=True)
    model.tok_emb, model.pos_emb = tokens, positions
    for i, block in enumerate(model.blocks):
        for norm, name in ((block.ln1, "ln_1"), (block.ln2, "ln_2")):
            norm.gamma, norm.beta = take(f"h.{i}.{name}.weight"), take(f"h.{i}.{name}.bias")
        weights = np.split(take(f"h.{i}.attn.c_attn.weight"), 3 * len(block.attn.heads), axis=1)
        biases = np.split(take(f"h.{i}.attn.c_attn.bias"), 3 * len(block.attn.heads))
        for h, head in enumerate(block.attn.heads):
            # every head's Q, then every head's K, then every head's V
            q, k, v = h, h + len(block.attn.heads), h + 2 * len(block.attn.heads)
            head.Wq, head.Wk, head.Wv = (np.ascontiguousarray(weights[j]) for j in (q, k, v))
            head.bq, head.bk, head.bv = biases[q], biases[k], biases[v]
        block.attn.Wo, block.attn.bo = take(f"h.{i}.attn.c_proj.weight"), take(f"h.{i}.attn.c_proj.bias")
        block.ff.W1, block.ff.b1 = take(f"h.{i}.mlp.c_fc.weight"), take(f"h.{i}.mlp.c_fc.bias")
        block.ff.W2, block.ff.b2 = take(f"h.{i}.mlp.c_proj.weight"), take(f"h.{i}.mlp.c_proj.bias")
    model.ln_f.gamma, model.ln_f.beta = take("ln_f.weight"), take("ln_f.bias")
    if left:
        raise ValueError(f"{path} has weights this model has no place for: {', '.join(sorted(left))}")
    return model


def fetch_weights(path):
    """Download GPT-2's weights to `path` unless they're there already. Either way,
    check that they're the published ones."""
    path = pathlib.Path(path)
    if not path.exists():
        print("downloading GPT-2's weights, 548 MB, once")
        unfinished = path.with_suffix(".part")
        with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as response, open(unfinished, "wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
        unfinished.rename(path)
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"{path} isn't GPT-2's published weights: its SHA-256 is different. "
                             "Delete it to download them again")
    return path


def main():
    parser = argparse.ArgumentParser(description="Continue a text with GPT-2, in NumPy.")
    parser.add_argument("prompt", nargs="?", default="The three laws of robotics are")
    parser.add_argument("--tokens", type=int, default=40, help="how many to add (default 40)")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="0 always takes the likeliest token (default 0.8)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    folder = pathlib.Path(FOLDER)
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = GPT2Tokenizer.load(fetch_merges(folder / "merges.bpe"))
    model = load_gpt2(fetch_weights(folder / "model.safetensors"))
    text = BPEDataset(args.prompt, model.block_size, tokenizer=tokenizer)
    print(generate_cached(model, text, args.prompt, args.tokens, seed=args.seed,
                          temperature=args.temperature))


if __name__ == "__main__":
    main()
