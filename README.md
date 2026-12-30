# Glassbox

[![CI](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/glassbox/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies: NumPy only](https://img.shields.io/badge/dependencies-numpy%20only-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/devfrankduah/glassbox/blob/main/notebooks/train_glassbox_colab.ipynb)

A small transformer, the kind of model behind ChatGPT, written from scratch in NumPy. It trains
on your laptop in seconds, writes text, and draws which earlier characters it looks at as it
reads.

It's for learning how these models work. Training a model means changing its numbers a little at a
time so that its guesses get better, and a gradient says which way to change each one. PyTorch and
the like work the gradients out for you. Here you can read every one: they're written by hand and
checked against a slow method that needs no formula, and against PyTorch. The model and its
gradients take about 1,250 lines. The same code builds a model like GPT-2 or like Llama, which
differ in details such as how they keep track of positions, and it runs
[the real GPT-2](#write-with-the-real-gpt-2).

![A terminal: glassbox writes a text with GPT-2. Then a comparison with Hugging Face's GPT-2 says
"same" for five texts, for every layer and for the gradients of all 124,439,808
weights](docs/gpt2-run.svg)

That's from [a run on GitHub](https://github.com/devfrankduah/glassbox/actions/workflows/gpt2.yml),
and [docs/gpt2-run](docs/gpt2-run) has everything it printed.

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

The loss says how wrong its guesses are, so lower is better. The passage is short and repeated, and
the model has learned it by heart, so it recites.

The parts of a transformer that look back at earlier text are called attention heads. This model has
eight, and the demo saves a picture of each in `glassbox_out/`. This is the first:

![A grid with "to be or not to" down the side and along the top. The darkest squares are mostly on
the diagonal](docs/attention-head.svg)

Each row is a character of "to be or not to". The darker a square, the more this head takes from the
character above it. This one looks mostly at the character itself. No head can look ahead, so the
top right is empty.

The other commands:

| Command | What it does |
| ------- | ------------ |
| `python -m glassbox.web` | serves a local dashboard at http://localhost:8000, where you can watch a model train (change the port with `--port`) |
| `python -m glassbox.gradcheck` | checks the gradients of the basic steps, and exits with 1 if any is wrong. The tests check the rest |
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

## Write with the real GPT-2

```text
$ python -m glassbox.gpt2 "The three laws of robotics are"
The three laws of robotics are similar.

First, if you're flying with a rocket, you can fly with a robot, and if you're flying alone (with an autonomous vehicle) you can move with one or more
```

This is the smallest GPT-2 that OpenAI published, with 124 million weights. The first time, the
command downloads them (548 MB) and checks them. It still needs nothing but NumPy. GPT-2 continues
a text and doesn't answer questions. 40 words or parts of words take
about 10 seconds.

I compared every layer with PyTorch's version, on the same weights and the same text.
[docs/gpt2.md](docs/gpt2.md) has the numbers.

[**One sentence through GPT-2**](docs/one-sentence.md) shows what happens inside, in pictures with real
numbers. It's written for people who don't program.

## Two experiments

**Should a small model read characters or word pieces?** Word pieces did better. On text it hadn't
seen, the model needed 2.54 bits for each character with them and 2.70 without (lower is better).
Both saw the same amount of text at a time and in all. But the one with word pieces was also half as
large again, so this doesn't settle it. [docs/characters-or-bpe.md](docs/characters-or-bpe.md)

**What does each of four layers add?** I checked how well a simple classifier
can tell, from what each layer passes on, whether a space or line break comes next. Always saying no
is right 81.2% of the time, and going by the current character alone 85.8%. What goes into the first
layer gives 85.7%, and what comes out of the fourth 91.8%. Each layer in between adds a little, so
the model does use the text before that character.
[docs/linear-probe.md](docs/linear-probe.md)

## What it can't do

- It can't save a model it trained, and GPT-2's are the only published weights it can load.
- The models it trains are small, learn from a little text and run on a CPU. They write in the
  style of that text and don't answer questions.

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
