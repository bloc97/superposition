# Porting Token Superposition Training

Implement the three hooks in [snippets.py](snippets.py) using the target framework's existing tokenizer, embedding table, causal transformer, and vocabulary head. The recipes use one vocabulary distribution per bag. PyTorch is needed only to run the reference functions.

## What to preserve from the paper

TST spends a fraction `r` of optimizer updates predicting the next non-overlapping bag of `s` contiguous tokens, then resumes ordinary autoregressive training from that checkpoint. For the main equal-compute comparison, increase raw input length by `s` during phase one so the transformer still processes the baseline number of positions. The data budget consequently grows. To reproduce an equal-data or batch-scaled control, use that control's own length, batch size, and stopping step.

Both `s` and `r` are experimental choices. The four dense reference recipes use `s = 6` and `r = 0.3`. The recovered model places each bag at the RoPE position of its first raw token. Preserve that choice for checkout parity. Keep the input embeddings and vocabulary head across the switch. Reinitializing both raised the 3B final loss from 2.676 to 2.938 in Table 3.

For a specific reproduction, look up the paper target, source measurement units, and checkpoint ancestry before choosing a recipe. [Experiment index and results](REPRODUCING.md) · [Paper and citation](README.md#cite-this-work)

## Integrate the three hooks

1. **Trainer, before the model call.** Form a standard next-token batch from a stream of `L + 1` tokens. Take the first `L` as inputs and the last `L` as labels. During superposition call `fold_inputs` on the inputs only. A batch of shape `[B, L]` becomes `[B, M, s]`, with bag size `s` and model length `M = L / s`. Count raw training tokens using `B × L`.
2. **Model, at the embedding lookup.** For grouped inputs call `embed_bags` with the existing embedding table. It averages the embeddings in float32 and restores their original dtype. Pass the resulting `[B, M, D]` embeddings through the transformer once. Use a causal mask over `M` positions. Pass the returned `[B, M]` position IDs to RoPE throughout the model. Bag `j` uses raw position `j × s`, so the rotary table must cover at least `(M - 1) × s + 1` entries. This position spacing reproduces the recovered TorchTitan code. If the framework constructs masks or positions before the model call, set them at that earlier point. For document-isolated packing, form bags within each document and honor its boundaries in the mask and labels.
3. **Objective, after the vocabulary head.** Call `next_bag_loss(logits, labels)` with logits shaped `[B, M, V]` and the flat, already next-token-shifted labels. If the host model shifts labels internally, request logits and compute this loss outside that built-in path. The extra shift is `s - 1`. Repeated token IDs contribute once per occurrence. Each offset gets a mean CE over its valid batch and sequence entries, then the offset means get equal weight. The single-head TorchTitan fork adds a singleton head axis as a mode signal. A port can select the loss directly from the training phase. For a fused implementation with the same contract (one pass over the logits instead of `s` cross-entropy calls, so the head's activation memory stays at plain cross-entropy size), see [triton_bag_ce.py](triton_bag_ce.py); [bench_triton_bag_ce.py](bench_triton_bag_ce.py) checks it against the reference and reports the timing and memory.

With `s = 2` and the stream `a b c d e f g`, the exact training pairs are

| Input bag | RoPE position | Targets |
|---|---:|---|
| a b | 0 | c, d |
| c d | 2 | e, f |
| e f | 4 | g, ignored |

The masked tail matters for numerical parity. The first offset averages three predictions in this example and the second averages two. The source assumes each offset has at least one valid target across the batch. With padded or very short batches, enforce that precondition before applying the reference reduction.

## Switch phases at the checkpoint

Choose a TOML recipe under [configs](configs/). Phase end steps are cumulative optimizer updates. Keep the model at 2,048 positions per example throughout these recipes. A superposition update consumes six times as many raw tokens as a recovery update at the same global batch size.

| Recipe | Last superposition update | Final update |
|---|---:|---:|
| [270M, short](configs/270m-20k.toml) | 6,000 | 20,000 |
| [270M, long](configs/270m-100k.toml) | 30,000 | 100,000 |
| [600M](configs/600m-20k.toml) | 6,000 | 20,000 |
| [3B](configs/3b-20k.toml) | 6,000 | 20,000 |

Save a full training checkpoint after the final superposition update. Resume model weights, optimizer moments, scheduler step, data progress, and global step. Configure the recovery schedule using the recipe's total steps and decay ratio. The first resumed update uses ordinary two-dimensional input IDs, standard token positions, and standard next-token CE. Use this same token-level forward for ordinary validation and generation.

The 270M and 600M sweeps saved a checkpoint every 10% of the run and branched recovery from the 30% checkpoint for the main recipes. The 3B superposition phase ends at step 6,000.

## Check the port

- Use the toy stream above to check input bags, RoPE IDs, and every target, including the last one.
- With bag size one, compare logits, loss, and gradients with the framework's ordinary causal LM step using the same weights and tokens.
- With bag size greater than one, compare the embeddings, loss, and gradients against the reference with repeated tokens and a partial final target bag. Confirm gradients reach every contributing embedding.
- Resume across the phase boundary on a tiny run. Check the next global step, learning rate, input length, and ordinary token-level logits.

## Source scope

The method is described in *Efficient Pre-Training with Token Superposition* by Bowen Peng, Théo Gigant, and Jeffrey Quesnelle, Section 3 and Appendix A. The snippets are adapted from the TorchTitan training loop, model forward, and cross-entropy loss.

The four dense recipes cover the 270M, 600M, and 3B runs with uniform single-head loss. Each preset in the reproduction guide has a paper-specific identifier. The guide also includes published MoE results.
