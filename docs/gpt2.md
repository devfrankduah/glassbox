# GPT-2, the real one

glassbox can load the smallest GPT-2 that OpenAI published and write with it:

```bash
python -m glassbox.gpt2 "The three laws of robotics are"
```

```text
The three laws of robotics are similar.

First, if you're flying with a rocket, you can fly with a robot, and if you're flying alone (with an autonomous vehicle) you can move with one or more
```

The first run downloads two files to `glassbox_out/gpt2`: the weights (548 MB, 124 million numbers)
and the tokenizer's merges (456 KB). It checks that both are the published ones. Nothing is
installed besides NumPy. Turning text into tokens is [cleave's](https://github.com/devfrankduah/cleave)
code, copied into this repository, and the model is the one in `glassbox/model.py`.
`--tokens`, `--temperature` and `--seed` change how much it writes and how freely.

In Python:

```python
from glassbox.gpt2 import fetch_weights, load_gpt2

model = load_gpt2(fetch_weights("model.safetensors"))
```

## What had to change

GPT-2 is nearly the model that `arch="gpt2"` builds. Two things were missing:

- **Biases in attention.** GPT-2 adds a constant vector after each of attention's four
  projections. The models trained here do without. `attn_bias=True` adds them, with their gradients.
- **One matrix for reading and writing.** GPT-2 uses its token embedding again as the last layer.
  `tie_weights=True` already did that for the Llama preset.

The rest is reading the file. Its format, safetensors, is a list of names, shapes and positions, and
then the numbers. GPT-2 keeps the queries, keys and values of all 12 heads in one matrix of 768 by
2,304, so `glassbox/gpt2.py` cuts it into 36 pieces.

One thing is easy to get wrong and hard to see. A key's bias has no effect at all: it adds the same amount to
all of a query's scores, and the softmax cancels that. A mistake there changes no output, so
the test compares the keys themselves.

## How it was checked

`tests/against_pytorch.py` gives the same weights and the same tokens to glassbox and to
[Hugging Face's](https://github.com/huggingface/transformers) GPT-2 and Llama, which run on PyTorch.
PyTorch works out its gradients by itself, so agreeing with it doesn't depend on a formula written
here.

### Small models with random weights

Each row is five models with different random weights, in 64-bit numbers. The columns give the
largest difference anywhere, divided by the typical size of the numbers compared.

| Model | Every layer | Logits | Every weight's gradient | Logits from the KV cache |
| ----- | ----------: | -----: | ----------------------: | -----------------------: |
| GPT-2, 90,912 weights | 7e-15 | 3e-15 | 3e-13 | 4e-15 |
| Llama, 88,128 weights | 1e-14 | 7e-15 | 4e-14 | 8e-15 |
| Llama, two query heads to a key head | 7e-15 | 6e-15 | 3e-14 | 8e-15 |
| Llama, one key head for all four | 1e-14 | 6e-15 | 4e-14 | 8e-15 |

"Every layer" covers the numbers each layer passes on, the attention weights and the last norm's
output, and for GPT-2 the queries, keys and values. A 64-bit number is only good to about 1e-16, and a few hundred
steps of rounding give differences like these. A wrong formula would give one near 1. The limit is 1e-9.

CI runs this on every pull request that changes more than the docs, and these numbers are from a run on
2026-12-28 with PyTorch 2.16.0,
transformers 5.27.1 and NumPy 2.6.0. Both programs always use 32-bit numbers for some of
Llama's steps, whatever the rest uses. For this test they're made to use 64 bits throughout. Before that,
rounding alone put one gradient 1.5e-5 apart.

### The published GPT-2

The same comparison with OpenAI's weights, on three texts: English, code, and a mix of other languages.
Each number is again the largest difference anywhere, divided by the typical size.

| Text | Numbers | Tokens | Every layer | Logits | Every weight's gradient | Logits from the KV cache |
| ---- | ------- | -----: | ----------: | -----: | ----------------------: | -----------------------: |
| English | 64-bit | 512 | 6e-13 | 1e-14 | 7e-11 | 2e-13 |
| code | 64-bit | 512 | 2e-12 | 1e-13 | 1e-10 | 5e-13 |
| other languages | 64-bit | 512 | 2e-12 | 3e-14 | 9e-10 | 8e-13 |
| English | 32-bit | 1,024 | 1e-3 | 5e-5 | 0.9 | 6e-4 |
| code | 32-bit | 1,024 | 2e-3 | 6e-5 | 0.8 | 4e-4 |
| other languages | 32-bit | 1,024 | 5e-4 | 2e-5 | 2.6 | 5e-4 |

The 64-bit rows say that both programs compute the same thing. Their limit was 1e-9 at first, and these
numbers stayed under it. The first run on GitHub's machines didn't: one gradient was 1.1e-9 apart, for
the text in other languages. In 32 bits the same gradients were 1.0 apart, so the gap got 900 million times smaller.
Rounding gets 540 million times smaller from 32 to 64 bits, and a wrong formula stays as wrong as it was. So
that was rounding, and the limit for this part is now 1e-8.

The 32-bit gradients look wrong and aren't.
To see whose rounding that is, the script also compares each program with itself, on 512 tokens of English.
Where a row stands for all 12 layers, it gives the worst of them:

| Gradient of | glassbox, 32 against 64 bits | PyTorch, 32 against 64 bits | The two, both in 32 bits |
| ----------- | ---------------------------: | --------------------------: | -----------------------: |
| the token embedding | 0.004 | 0.07 | 0.07 |
| the query weights | 0.007 | 0.49 | 0.49 |
| the key weights | 0.005 | 0.31 | 0.31 |
| the feed-forward's second weights | 0.007 | 0.55 | 0.56 |

So nearly all of the gap is PyTorch's rounding on that machine's CPU. I don't know which step it comes from: with
LayerNorm and the loss written out by hand in PyTorch it stayed the same. It's also smaller than it looks,
because a few of these gradients are far larger than the rest. In the two arrays I checked, the largest
number was 70 and 160 times the typical one.

Both also write the same text. After each of five prompts they took the likeliest token 100 times and
ended up with the same 100 tokens, in 32 and in 64 bits.

This part needs the download and about 9 GB of memory, so CI leaves it out. A
[workflow of its own](https://github.com/devfrankduah/glassbox/actions/workflows/gpt2.yml) runs it on
GitHub when someone starts it. [gpt2-run](gpt2-run) is what one of those runs printed, and the README's
recording is drawn from it. That was another machine, so its numbers aren't exactly the ones above. To
repeat it on yours:

```bash
pip install torch transformers
python tests/against_pytorch.py --gpt2
```

These numbers are from a run on 2026-12-29 with PyTorch 2.14.1, transformers 5.27.1 and NumPy 2.4.6. It took
about 10 minutes on a rented machine without a GPU.

## What to expect from it

This is a model from 2019 that continues text. It doesn't answer questions, and it makes things
up. glassbox runs it on the CPU, one head at a time, so it's slow. On a machine with two cores, 40 tokens took 9 to 11
seconds, loading included, and 1.1 GB of memory.

It holds at most 1,024 tokens, prompt included. Past that `generate_cached` gets much worse, as it
does for the small models.
