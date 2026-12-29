# What glassbox can't do

- It's a teaching model: small, character-level by default, trained on a
  little text. It isn't a competitive language model.
- The head descriptions from `interpret.py` are heuristics, a starting point to
  check rather than a claim about what a head computes.
- Past the trained context length, `generate` crops the text to the last
  `block_size` tokens and predicts about as well as before. `generate_cached` clamps
  positions and slides the KV window, so it predicts much worse there, and the two
  can give different text.
- There's no dropout and no learning-rate schedule.
- A model you trained can't be saved, and GPT-2's are the only published weights it can load.
- GPT-2 runs on the CPU here, one attention head at a time: about 10 seconds for 40 tokens on two
  cores, loading included.
- Multi-head attention loops over its heads, which is easier to read than one
  batched tensor op and slower. Grouped-query attention is batched.
- NumPy on a CPU is slow. The Colab notebook trains a larger config, still on the
  CPU; anything bigger belongs in a framework.
