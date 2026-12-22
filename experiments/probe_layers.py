"""
probe_layers.py: what can a linear probe read from each layer of a small model?

    python experiments/probe_layers.py                 # Tiny Shakespeare, fetched once (1.1 MB)
    python experiments/probe_layers.py --corpus FILE   # any UTF-8 text file

Trains a 4-layer character model on the first 90% of the text. Then, at each
depth of its residual stream (the embeddings, and after each block), it fits a
linear probe (logistic regression) to answer one question about each position:
is the NEXT character whitespace? Probes are fitted on windows from the first
half of the held-out 10% and scored on windows from the second half.

A probe's accuracy alone says little, so every number comes with checks:

- majority class: always answer "not whitespace"
- current-character lookup: the best answer from the current character alone,
  with no model at all
- untrained model: the same architecture with its random starting weights
- control task (Hewitt and Liang, 2019): each character type gets a random
  label, with the same share of 1s as the real task. A probe that scores well
  on it is reading which character is there, not the property. Selectivity is
  task accuracy minus control accuracy.
- shuffled labels: the probe-training labels in random order, so there is
  nothing real to learn

Three model seeds. The timebox is 20 minutes on two CPU threads.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # run from a checkout without installing

from experiments.char_vs_bpe import MIN_CORPUS_CHARS, load_corpus  # noqa: E402
from glassbox.data import CharDataset, train  # noqa: E402
from glassbox.interpret import fit_linear_probe, probe_predict, residual_stream  # noqa: E402
from glassbox.model import GPT  # noqa: E402

MODEL = dict(d_model=64, n_heads=4, n_layers=4)
STEPS, BATCH, LR = 2000, 16, 3e-3
BLOCK = 64
SEEDS = (0, 1, 2)
WINDOWS = 400            # windows of BLOCK positions per probe split
WHITESPACE = " \n\t"


def held_out_windows(ids, block, n_windows):
    """Up to n_windows non-overlapping (x, y) windows spread evenly over ids,
    where y is x shifted by one."""
    starts = np.arange(0, len(ids) - block - 1, block)
    if len(starts) > n_windows:
        starts = starts[np.linspace(0, len(starts) - 1, n_windows).round().astype(int)]
    x = np.stack([ids[s:s + block] for s in starts])
    y = np.stack([ids[s + 1:s + 1 + block] for s in starts])
    return x, y


def whitespace_ids(ds):
    return np.array([ds.stoi[c] for c in WHITESPACE if c in ds.stoi], dtype=np.int64)


def control_task_mapping(vocab_size, base_rate, rng):
    """Hewitt and Liang's control task: one random label per character type,
    1 with probability base_rate. A position's label is its current
    character's entry."""
    return (rng.random(vocab_size) < base_rate).astype(np.int64)


def lookup_accuracy(train_cur, train_y, test_cur, test_y):
    """Answer each test position with the majority label that its current
    character had in training (the overall majority for unseen characters).
    Ties go to 1."""
    overall = int(train_y.mean() >= 0.5)
    ones = np.bincount(train_cur, weights=train_y, minlength=test_cur.max() + 1)
    seen = np.bincount(train_cur, minlength=test_cur.max() + 1)
    guess = np.where(seen[test_cur] > 0, (ones[test_cur] * 2 >= seen[test_cur]).astype(np.int64),
                     overall)
    return float((guess == test_y).mean())


def probe_labels(ds, probe_split, rng):
    """(fit, score) labels for each probe task, keyed "whitespace", "control"
    and "shuffled". The shuffled task fits on the real labels in random order
    and is scored against the real labels."""
    (fit_x, fit_y), (test_x, test_y) = probe_split
    ws = whitespace_ids(ds)
    fit_label = np.isin(fit_y, ws).reshape(-1).astype(np.int64)
    test_label = np.isin(test_y, ws).reshape(-1).astype(np.int64)
    control = control_task_mapping(ds.vocab_size, fit_label.mean(), rng)
    return {"whitespace": (fit_label, test_label),
            "control": (control[fit_x.reshape(-1)], control[test_x.reshape(-1)]),
            "shuffled": (rng.permutation(fit_label), test_label)}


def depth_features(model, x, batch=64):
    """Residual-stream features at every depth for windows x: a list of
    (N, d_model) arrays, one per depth, N = x.size."""
    chunks = [residual_stream(model, x[i:i + batch]) for i in range(0, len(x), batch)]
    return [np.concatenate([c[d].reshape(-1, c[d].shape[-1]) for c in chunks])
            for d in range(len(chunks[0]))]


def probe_accuracy(train_x, train_y, test_x, test_y):
    return float((probe_predict(fit_linear_probe(train_x, train_y), test_x) == test_y).mean())


def run_seed(ds, train_ids, probe_split, seed, steps=STEPS, model_kwargs=MODEL):
    """Train one model and probe it, and its untrained twin, at every depth.
    Returns {"trained", "untrained", "control", "shuffled"}: one accuracy per depth."""
    (fit_x, _), (test_x, _) = probe_split
    labels = probe_labels(ds, probe_split, np.random.default_rng(seed))

    untrained = GPT(vocab_size=ds.vocab_size, block_size=BLOCK, seed=seed, **model_kwargs)
    model = copy.deepcopy(untrained)
    train_ds = copy.copy(ds)
    train_ds.data = train_ids
    train(model, train_ds, steps=steps, batch_size=BATCH, lr=LR, seed=seed, log_every=steps)

    out = {"trained": [], "untrained": [], "control": [], "shuffled": []}
    for name, m in (("trained", model), ("untrained", untrained)):
        tasks = ("whitespace", "control", "shuffled") if name == "trained" else ("whitespace",)
        for f_fit, f_test in zip(depth_features(m, fit_x), depth_features(m, test_x)):
            for task in tasks:
                fit_label, test_label = labels[task]
                column = name if task == "whitespace" else task
                out[column].append(probe_accuracy(f_fit, fit_label, f_test, test_label))
    return out


def _cell(values):
    return f"{100 * np.mean(values):.1f}% ({100 * min(values):.1f} to {100 * max(values):.1f})"


def table(results, n_layers):
    """Markdown table: mean over seeds, and the range, for every depth."""
    names = ["embeddings"] + [f"after block {i}" for i in range(1, n_layers + 1)]
    lines = ["| Residual stream | Trained model | Untrained model | Control task | "
             "Selectivity | Shuffled labels |",
             "| --------------- | ------------: | --------------: | -----------: | "
             "----------: | --------------: |"]
    for d, name in enumerate(names):
        col = {k: [r[k][d] for r in results] for k in results[0]}
        sel = [t - c for t, c in zip(col["trained"], col["control"])]
        lines.append(f"| {name} | {_cell(col['trained'])} | {_cell(col['untrained'])} | "
                     f"{_cell(col['control'])} | {100 * np.mean(sel):.1f} points | "
                     f"{_cell(col['shuffled'])} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", help="UTF-8 text file (default: Tiny Shakespeare)")
    opts = parser.parse_args(argv)

    text = load_corpus(opts.corpus)
    if len(text) < MIN_CORPUS_CHARS:
        raise SystemExit(f"the corpus has {len(text):,} characters; this needs at least "
                         f"{MIN_CORPUS_CHARS:,} so the held-out tenth can fill some windows")
    cut = int(len(text) * 0.9)
    ds = CharDataset(text, BLOCK)                 # vocabulary from all characters
    train_ids, held = ds.encode(text[:cut]), ds.encode(text[cut:])
    half = len(held) // 2
    split = (held_out_windows(held[:half], BLOCK, WINDOWS), held_out_windows(held[half:], BLOCK, WINDOWS))
    (fit_x, fit_y), (test_x, test_y) = split
    ws = whitespace_ids(ds)
    fit_label = np.isin(fit_y, ws).reshape(-1).astype(np.int64)
    test_label = np.isin(test_y, ws).reshape(-1).astype(np.int64)
    print(f"probe positions: {fit_label.size:,} to fit, {test_label.size:,} to score; "
          f"next character is whitespace in {100 * test_label.mean():.1f}% of scored positions")

    t0 = time.time()
    results = []
    for seed in SEEDS:
        results.append(run_seed(ds, train_ids, split, seed))
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

    print()
    print(table(results, MODEL["n_layers"]))
    print()
    majority = max(test_label.mean(), 1 - test_label.mean())
    print(f"majority class: {100 * majority:.1f}%")
    print(f"current-character lookup: "
          f"{100 * lookup_accuracy(fit_x.reshape(-1), fit_label, test_x.reshape(-1), test_label):.1f}%")
    print(f"total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
