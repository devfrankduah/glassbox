"""
demo.py -- the whole story in one run.

    python -m glassbox.demo

It (1) proves the hand-written gradients are correct, (2) trains the
from-scratch transformer on a small text until it learns, (3) generates a
sample, and (4) writes attention-map SVGs so you can see what each head
learned. Everything runs on a CPU in a couple of minutes.
"""

from __future__ import annotations

import os

from .model import GPT
from .data import CharDataset, train, generate
from .gradcheck import run_all_checks
from .interpret import attention_svg, summarize_head


SAMPLE_TEXT = (
    "to be or not to be that is the question "
    "whether tis nobler in the mind to suffer "
    "the slings and arrows of outrageous fortune "
) * 40


def main(out_dir="glassbox_out", steps=300):
    print("=" * 60)
    print("STEP 1 — prove the gradients are correct")
    print("=" * 60)
    assert run_all_checks(), "gradient check failed"

    print()
    print("=" * 60)
    print("STEP 2 — train the from-scratch transformer")
    print("=" * 60)
    ds = CharDataset(SAMPLE_TEXT, block_size=32)
    print(f"vocab={ds.vocab_size} chars, dataset={len(ds.data)} chars")
    model = GPT(vocab_size=ds.vocab_size, d_model=64, n_heads=4, n_layers=2,
                block_size=32, seed=0)
    before = generate(model, ds, "to be ", 40, seed=1)
    hist = train(model, ds, steps=steps, batch_size=16, lr=3e-3, log_every=50)
    after = generate(model, ds, "to be ", 40, seed=1)

    print()
    print(f"loss: {hist[0]:.3f} -> {hist[-1]:.3f}")
    print(f"BEFORE training: {before!r}")
    print(f"AFTER  training: {after!r}")

    print()
    print("=" * 60)
    print("STEP 3 — what did the attention heads learn?")
    print("=" * 60)
    prompt = "to be or not to"
    model.forward(ds.encode(prompt)[None])
    maps = model.attention_maps()
    os.makedirs(out_dir, exist_ok=True)
    for li, layer in enumerate(maps):
        for hi, head in enumerate(layer):
            desc = summarize_head(head[0])
            print(f"  layer {li} head {hi}: {desc}")
            svg = attention_svg(head[0], list(prompt),
                                title=f"layer {li} · head {hi} — {desc}")
            path = os.path.join(out_dir, f"attention_L{li}_H{hi}.svg")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(svg)
    print(f"\nAttention maps written to {out_dir}/")


if __name__ == "__main__":
    main()
