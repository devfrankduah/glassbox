# What the tests check

These tests are in `tests/test_glassbox.py`. `python tests/claims.py` checks
that every claim here names a test that exists, and CI runs it.

| Claim | Test |
| ----- | ---- |
| Each primitive's backward matches a numerical gradient: matmul, softmax, LayerNorm, GELU and the fused softmax cross-entropy | `test_all_primitive_gradients_pass` |
| So do RMSNorm, RoPE, SwiGLU, multi-head attention, grouped-query attention with its four weights, and every weight in both full models: the embeddings, the norms, each head's query, key and value, the output projection and the feed-forward layer | `test_rmsnorm_gradient`, `test_rope_gradient_and_norm_preserving`, `test_swiglu_gradient`, `test_attention_input_gradient`, `test_gqa_gradient`, `test_gqa_weight_gradients`, `test_full_model_gradient`, `test_full_model_gradient_llama` |
| With biases in attention and one matrix for reading and writing, as GPT-2 has them, every weight's gradient matches too | `test_gradients_with_attention_biases_and_tied_weights` |
| The recording in the README shows what the run on GitHub printed, and says where lines are left out | `test_the_recording_shows_what_the_run_printed` |
| The page about one sentence has the numbers and pictures from the run with the real GPT-2 | `test_the_page_about_one_sentence_shows_what_the_run_found` |
| A GPT-2 checkpoint fills every weight of the model. One with a missing weight, a spare one or other bytes than the published ones is refused | `test_a_gpt2_checkpoint_fills_every_weight`, `test_a_checkpoint_that_doesnt_fit_is_refused` |
| The causal mask is lower-triangular, and each row of attention is a distribution over its own position and earlier ones | `test_causal_mask_is_lower_triangular`, `test_attention_weights_are_causal_and_normalized` |
| RoPE keeps vector lengths, and a query-key dot product depends only on the distance between them | `test_rope_gradient_and_norm_preserving`, `test_rope_dot_product_depends_only_on_relative_position` |
| The Llama preset uses RMSNorm, RoPE, SwiGLU and a tied output projection, and both presets learn | `test_llama_arch_learns`, `test_weight_tying_shares_embedding`, `test_model_actually_learns` |
| Adam drives a quadratic to its minimum | `test_adam_decreases_a_quadratic` |
| Within the context window, `generate_cached` gives the same text and the same logits as the uncached path, whether each head has its own keys and values, each pair of heads shares them, or all the heads do | `test_kv_cache_matches_slow_path`, `test_kv_cache_greedy_matches_uncached_for_mha_gqa_mqa`, `test_kv_cache_logits_match_full_forward_for_mha_gqa_mqa` |
| The KV cache stays a window of `block_size` positions, and grouped-query attention makes it `n_heads / n_kv_heads` times smaller | `test_kv_cache_is_bounded_to_block_size`, `test_gqa_kv_cache_shrinks_by_head_ratio` |
| Over model seeds 0 to 9, the Llama preset starts within 0.06 of ln(vocab), and the GPT-2 preset starts above the Llama preset in 9 | `test_initial_loss_claim_across_ten_seeds` |
| `BPEDataset` round-trips any valid Unicode text, keeps to its vocabulary size, and encodes a held-out split with the training split's tokenizer | `test_bpe_dataset_roundtrips_training_and_unseen_text`, `test_bpe_dataset_compresses_and_honors_vocab_size`, `test_bpe_dataset_heldout_split_reuses_the_training_tokenizer`, `test_bpe_dataset_batches_are_shifted_windows_a_model_can_train_on` |
| Loading a tokenizer file never runs code in it: pickled data is refused | `test_loading_a_tokenizer_refuses_pickled_data` |
| `residual_stream` gives one state per depth, ending at the logits, and a linear probe finds a linear label but not a shuffled one | `test_residual_stream_has_one_state_per_depth_and_ends_at_the_logits`, `test_linear_probe_finds_a_linear_label_and_not_a_shuffled_one` |
| The probe experiment runs end to end on a small text | `test_probe_experiment_helpers`, `test_probe_experiment_runs_end_to_end_on_a_small_text` |

`tests/against_pytorch.py` also compares every layer, gradient and KV cache with Hugging Face's GPT-2 and
Llama on PyTorch. CI runs it on small random models. [gpt2.md](gpt2.md) has the results, with those of the
published GPT-2.

The tables in [characters-or-bpe.md](characters-or-bpe.md) and
[linear-probe.md](linear-probe.md) come from the full runs described there. They download Tiny Shakespeare, so CI doesn't rerun them.


