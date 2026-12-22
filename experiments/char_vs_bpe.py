"""
char_vs_bpe.py: characters or byte-level BPE tokens, on the same model?

    python experiments/char_vs_bpe.py                 # fetches Tiny Shakespeare once (1.1 MB)
    python experiments/char_vs_bpe.py --corpus FILE   # any UTF-8 text file

Trains the same transformer on the first 90% of the text twice: once on
characters, once on BPE tokens whose vocabulary is learned from that 90% only.
Steps, batch size, learning rate and seed are the same. Both are then scored on
the last 10% in bits per character: the total cross-entropy over the held-out
text, in bits, divided by the number of characters it covers. Loss per token
can't be compared, because a BPE token covers about two characters.

Two things differ besides the tokens: at the same block size and steps, the
BPE model sees about twice as many characters of context and reads about twice
as many characters of training text. Two more runs control for them. A BPE run
at half the block size matches the character model on both, since halving the
block also halves the tokens per step. A character run with about twice the
steps matches the full-block BPE run on characters read, leaving BPE only its
longer context.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import os
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # run from a checkout without installing

from glassbox.data import BPEDataset, CharDataset, train  # noqa: E402
from glassbox.model import GPT  # noqa: E402

CORPUS_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
              "data/tinyshakespeare/input.txt")
CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
CORPUS_CACHE = os.path.join(HERE, "data", "tinyshakespeare.txt")

MODEL = dict(d_model=64, n_heads=4, n_layers=2)
STEPS, BATCH, LR = 2000, 16, 3e-3
BLOCK = 64
BPE_VOCAB = 512
SEEDS = (0, 1, 2)
EVAL_BATCH = 64


MIN_CORPUS_CHARS = 20_000


def load_corpus(path):
    if path is not None:
        with open(path, encoding="utf-8") as f:
            return f.read()
    raw = None
    if os.path.exists(CORPUS_CACHE):
        with open(CORPUS_CACHE, "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != CORPUS_SHA256:
            print("cached corpus doesn't match its checksum; fetching it again")
            raw = None
    if raw is None:
        print(f"fetching {CORPUS_URL}")
        with urllib.request.urlopen(CORPUS_URL, timeout=60) as resp:
            raw = resp.read(5_000_000)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != CORPUS_SHA256:
            raise SystemExit(f"corpus checksum mismatch: got {digest}")
        os.makedirs(os.path.dirname(CORPUS_CACHE), exist_ok=True)
        tmp = CORPUS_CACHE + ".part"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, CORPUS_CACHE)       # never leave a half-written cache
    return raw.decode("utf-8")


def heldout_bits_per_char(model, ids, chars_covered, block_size):
    """Score every held-out token after the first exactly once, in
    non-overlapping windows of up to block_size tokens."""
    windows = [(ids[s:s + block_size], ids[s + 1:s + 1 + block_size])
               for s in range(0, len(ids) - 1, block_size)]
    windows = [(x[:len(y)], y) for x, y in windows]
    full = [w for w in windows if len(w[1]) == block_size]
    tail = [w for w in windows if len(w[1]) < block_size]
    total_nats = 0.0
    for i in range(0, len(full), EVAL_BATCH):
        chunk = full[i:i + EVAL_BATCH]
        x = np.stack([w[0] for w in chunk])
        y = np.stack([w[1] for w in chunk])
        _, loss = model.forward(x, y)
        total_nats += float(loss) * y.size
    for x, y in tail:
        _, loss = model.forward(x[None], y[None])
        total_nats += float(loss) * y.size
    return total_nats / math.log(2) / chars_covered


def n_params(model):
    return sum(p.size for p, _ in model.params_and_grads())


def run(name, train_ds, held_ids, chars_covered, block_size, steps, seed):
    model = GPT(vocab_size=train_ds.vocab_size, block_size=block_size, seed=seed, **MODEL)
    train_ds = copy.copy(train_ds)                # same tokens, its own block size
    train_ds.block_size = block_size
    t0 = time.time()
    hist = train(model, train_ds, steps=steps, batch_size=BATCH, lr=LR,
                 seed=seed, log_every=steps)
    bpc = heldout_bits_per_char(model, held_ids, chars_covered, block_size)
    secs = time.time() - t0
    print(f"{name:28s} seed {seed}  train loss {hist[-1]:.3f}  held-out "
          f"{bpc:.3f} bits/char  ({secs:.0f}s)")
    return bpc, n_params(model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", help="UTF-8 text file (default: Tiny Shakespeare)")
    opts = parser.parse_args(argv)

    text = load_corpus(opts.corpus)
    if len(text) < MIN_CORPUS_CHARS:
        raise SystemExit(f"the corpus has {len(text):,} characters; this needs at least "
                         f"{MIN_CORPUS_CHARS:,} so the held-out tenth can fill some windows")
    cut = int(len(text) * 0.9)
    train_text, held_text = text[:cut], text[cut:]

    char_ds = CharDataset(text, BLOCK)            # vocabulary from all characters
    char_ds.data = char_ds.encode(train_text)     # but trains on the first 90% only
    char_held = char_ds.encode(held_text)

    t0 = time.time()
    bpe_ds = BPEDataset(train_text, BLOCK, vocab_size=BPE_VOCAB)
    bpe_held = bpe_ds.encode(held_text)
    print(f"BPE: {bpe_ds.vocab_size} tokens, learned in {time.time() - t0:.0f}s; "
          f"held-out {len(held_text):,} chars -> {len(bpe_held):,} tokens "
          f"({len(held_text) / len(bpe_held):.2f} chars per token)")
    bpe_covered = len(held_text) - len(bpe_ds.decode(bpe_held[:1]))
    # steps for the character model to read as many characters as BPE at block 64
    matched = round(STEPS * len(train_text) / len(bpe_ds.data))

    configs = [
        ("characters, block 64", char_ds, char_held, len(held_text) - 1, BLOCK, STEPS),
        ("BPE, block 64", bpe_ds, bpe_held, bpe_covered, BLOCK, STEPS),
        ("BPE, block 32", bpe_ds, bpe_held, bpe_covered, BLOCK // 2, STEPS),
        ("characters, block 64", char_ds, char_held, len(held_text) - 1, BLOCK, matched),
    ]
    rows = []
    for name, ds, held, covered, block, steps in configs:
        results = [run(name, ds, held, covered, block, steps, seed) for seed in SEEDS]
        bpcs = [r[0] for r in results]
        rows.append((name, steps, ds.vocab_size, results[0][1], bpcs))

    print()
    print("| Run | Steps | Vocabulary | Parameters | Held-out bits per char, mean | Range over seeds |")
    print("| --- | ----: | ---------: | ---------: | ---------------------------: | ---------------: |")
    for name, steps, vocab, params, bpcs in rows:
        print(f"| {name} | {steps:,} | {vocab} | {params:,} | {np.mean(bpcs):.3f} | "
              f"{min(bpcs):.3f} to {max(bpcs):.3f} |")


if __name__ == "__main__":
    main()
