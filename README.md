# Glassbox

[![CI](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies: NumPy only](https://img.shields.io/badge/dependencies-numpy%20only-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devfrankduah/glassbox/blob/main/notebooks/train_glassbox_colab.ipynb)

A small transformer, the kind of model behind ChatGPT, written from scratch in NumPy. It trains
on your laptop in seconds, writes text, and draws what each of its attention heads looks at.

It's for learning how these models work. A framework like PyTorch works out the gradients for
you, and here every one is written by hand, checked against a numerical gradient, and short
enough to read in one sitting. The same code builds a GPT-2 style model or a Llama style one.

## Try it

You need Python 3.11 or newer (`python3 --version` shows yours) and NumPy.

```bash
git clone https://github.com/devfrankduah/glassbox.git
cd glassbox
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pytest
python -m glassbox.demo
```

The demo checks the gradients, trains a two-layer model on a short Shakespeare passage in about
five seconds, and writes text before and after:

```text
loss: 3.576 -> 0.085
BEFORE training: 'to be qwawfmwfn qnmsdfbgbbrdewwoldbwibntotahf '
AFTER  training: 'to be that is the question whether tis nobler '
```

It also saves pictures of the attention heads in `glassbox_out/`. The other commands:

| Command | What it does |
| ------- | ------------ |
| `python -m glassbox.web` | serves a local dashboard at http://localhost:8000, where you can watch a model train (change the port with `--port`) |
| `python -m glassbox.gradcheck` | checks the basic hand-written gradients, and exits with 1 if any is wrong |
| `python -m pytest tests -q` | runs the tests |

In your own code, from the cloned folder:

```python
from glassbox import GPT, CharDataset, train, generate

text = "to be or not to be that is the question " * 40   # or open("yours.txt").read()
ds = CharDataset(text, block_size=32)
model = GPT(vocab_size=ds.vocab_size, d_model=64, n_heads=4, n_layers=2,
            block_size=32, arch="llama")
train(model, ds, steps=300)
# The vocabulary is the set of characters in the text, so the prompt must
# use only those characters.
print(generate(model, ds, text[:8], 200))
```

[docs/library.md](docs/library.md) has the other options.

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that script by
default.) The `python3` that comes with Apple's developer tools is 3.9: get a newer one from
[python.org](https://www.python.org/downloads/) or with `brew install python`, then open a new
terminal. On Debian and Ubuntu you also need the `python3-venv` package.

## Two experiments

**Should a small model read characters or word pieces?** Word pieces (BPE tokens) did better: 2.54
bits per character on text the model hadn't seen, against 2.70 for characters, with the same context
and the same amount of text read. The models that read word pieces were also larger, so this
doesn't settle it. [docs/characters-or-bpe.md](docs/characters-or-bpe.md)

**What does each layer know?** I asked a simple classifier to guess from each layer whether the
next character is a space or line break. It got 85.7% right from the first layer's input, no better
than looking at the current character, and 91.8% after the fourth layer.
[docs/linear-probe.md](docs/linear-probe.md)

## What it can't do

- It can't load a published model's weights or save a model it trained.
- The models are small, train on a little text and run on a CPU. They write in the style of
  that text and don't answer questions.

[docs/limits.md](docs/limits.md) has the rest.

## More

- [How the gradients are derived and checked](docs/gradients.md)
- [How the KV cache works](docs/concepts/kv-cache.md), which saves work when a model writes text
- [Each claim and the test behind it](docs/tests.md)
- [What each file is for](docs/files.md)

Glassbox is finished: I fix bugs and don't add features.

Related: [cleave](https://github.com/devfrankduah/cleave) is the tokenizer that glassbox has a copy
of. [forge](https://github.com/devfrankduah/forge) fine-tunes a copy of this transformer with LoRA.
[winnow](https://github.com/devfrankduah/winnow) shows when the tools an AI app uses have changed.

## License

MIT. See [LICENSE](LICENSE).
