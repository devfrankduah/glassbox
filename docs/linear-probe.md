# What does a linear probe read from each layer?

`python experiments/probe_layers.py` trains a 4-layer character model (the GPT-2
preset with `d_model` 64 and 4 heads, 2,000 steps) on the first 90% of Tiny
Shakespeare. At each depth of its
residual stream it then fits a linear probe (logistic regression) for one
question: is the next character whitespace? Probes are fitted on 25,600
positions from the first half of the held-out 10% and scored on 25,600 from
the second half. Three model seeds; each cell is the mean, with the range
over seeds in brackets:

| Residual stream | Trained model | Untrained model | Control task | Selectivity | Shuffled labels |
| --------------- | ------------: | --------------: | -----------: | ----------: | --------------: |
| embeddings | 85.7% (85.7 to 85.8) | 84.2% (83.9 to 84.6) | 99.7% (99.6 to 99.8) | -13.9 points | 81.2% (81.2 to 81.2) |
| after block 1 | 87.8% (87.4 to 88.0) | 81.4% (81.2 to 81.4) | 97.7% (95.9 to 98.8) | -9.9 points | 81.2% (81.2 to 81.2) |
| after block 2 | 89.7% (88.8 to 90.7) | 81.3% (81.2 to 81.4) | 97.2% (94.9 to 98.7) | -7.6 points | 81.2% (81.2 to 81.2) |
| after block 3 | 91.0% (90.3 to 91.5) | 81.2% (81.2 to 81.3) | 96.7% (94.0 to 98.5) | -5.7 points | 81.2% (81.2 to 81.2) |
| after block 4 | 91.8% (91.6 to 91.9) | 81.2% (81.2 to 81.2) | 96.1% (93.6 to 97.7) | -4.4 points | 81.2% (81.2 to 81.2) |

Two baselines need no probe: always answering "not whitespace" scores 81.2%,
and answering from the current character alone, with no model, scores 85.8%.

- **The embedding layer finds nothing the model computed.** 85.7% is the
  current-character lookup. A probe on the embeddings is reading which
  character is there, and after "," or "." the next one is usually whitespace.
- **Each block adds less than the one before**: 2.1, 1.9, 1.3 and 0.8
  points, up to 91.8% after block 4. Those 6 points over the lookup are the
  part a probe can credit to context the model built.
- **A random network looks almost as good at the embeddings** (84.2%),
  because random vectors are enough for a linear probe to tell 65 characters
  apart. Its later layers fall to the majority class: untrained, the first
  block adds a vector about 25 times the size of the embeddings (norm 5.7
  against 0.22), so the character is only there nonlinearly.
- **Selectivity is negative everywhere, and here that's misleading.** In the
  control task (Hewitt and Liang, 2019) each character type gets a random
  label, so the label is fixed by the current character and a perfect score
  is possible. The real task can't reach 100%, since the next character is
  uncertain. Task minus control compares two different ceilings. What the
  control column does show is that the current character stays readable at
  every depth (96 to 99.7%).
- **Shuffled labels give exactly the majority class** at every depth: a
  65-parameter probe can't memorize 25,600 random labels, so the high
  numbers aren't capacity alone.

The run takes about 5 minutes on two CPU threads (this one took 298
seconds). It's one small model, one property and three seeds. The three seeds
stay within 2 points of each other on the whitespace probe and within 4.5 on
the control task, but a different property or a bigger model could behave
differently.
