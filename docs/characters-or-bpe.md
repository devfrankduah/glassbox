# Characters or BPE tokens?

`python experiments/char_vs_bpe.py` trains the same model (the GPT-2 preset with 2
layers, `d_model` 64 and 4 heads) on the first 90% of Tiny Shakespeare, about 1M
characters, once on characters and once on BPE tokens with a 512-token vocabulary
learned from that 90% only. Steps (2,000), batch size (16), learning rate (3e-3,
with Adam) and seed are the same. Both are scored on the last 10%, in windows
that don't overlap, in bits per character: total held-out cross-entropy in bits
over the characters it covers. Loss per token can't be
compared, since a BPE token covers about 1.9 characters of the held-out
text (and 2.0 of the training text, which sets the context and text-read
columns). Three seeds each:

| Tokens | Steps | Block, in tokens | Context, about | Text read in training, about | Parameters | Held-out bits per char (mean) | Range over seeds |
| ------ | ----: | ---------------: | -------------: | ---------------------------: | ---------: | ----------------------------: | ---------------: |
| characters | 2,000 | 64 | 64 chars | 2.0M chars | 112,000 | 2.695 | 2.669 to 2.716 |
| BPE | 2,000 | 32 | 63 chars | 2.0M chars | 167,168 | 2.541 | 2.539 to 2.545 |
| BPE | 2,000 | 64 | 126 chars | 4.0M chars | 169,216 | 2.468 | 2.464 to 2.472 |
| characters | 3,932 | 64 | 64 chars | 4.0M chars | 112,000 | 2.560 | 2.535 to 2.575 |

At the same block and steps, BPE gets about twice the context and reads about
twice the text, so the second and fourth rows control for that. Matched on
both context and text read (first two rows), BPE is 0.15 bits per character
better. Matched on text read, with its longer context left in (last two
rows), it's 0.09 better. The seed ranges don't overlap in either pair.

What this doesn't settle: the BPE models have 55,000 to 57,000 more
parameters, all in the embedding and output layers. It's also one corpus,
one small model and short training. Around 2.5 bits per character is far
from what a well-trained model reaches, and the gap could change with
longer training. The script downloads Tiny Shakespeare (1.1 MB) once,
checks its SHA-256, and takes about 12 minutes on two CPU threads.
