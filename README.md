# Token Superposition Training

How much more text can a language model learn from at a fixed training budget? Token Superposition Training (TST) lets several consecutive tokens share one transformer position during the first part of pretraining. The second part returns the model to ordinary next-token prediction. [Read the paper](https://openreview.net/pdf?id=8td6EGze5A) · [OpenReview discussion](https://openreview.net/forum?id=8td6EGze5A#discussion)

With a bag size of two, the model averages the embeddings of `a` and `b`, then uses **one** vocabulary distribution to predict both `c` and `d`. Each target contributes a cross-entropy term. The main dense recipe groups 12,288 input tokens into 2,048 positions. After 30% of the optimizer steps, training resumes from the checkpoint with one token per position. The resulting model generates text in the usual way.

At 3B parameters, TST reached a final loss of **2.676 in 247 B200-hours**. A conventional run took **443 B200-hours** to reach **2.677**. TST used more text in that comparison, 105B raw tokens versus 75B. On the 10B-parameter MoE with 1B active parameters, the authors report **2.5× shorter training at matched loss**, with 49,983 updates versus 125,000. These are two measured operating points. The paper also reports equal-data controls, bag-size sweeps, and cases where increasing the bag size hurts. [Results and controls, Tables 1–2](https://openreview.net/pdf?id=8td6EGze5A)

## Use this repository

- **Implement TST in a trainer.** Start with the three PyTorch functions and the worked example in the porting guide. [Snippets](snippets.py) · [Porting guide](AGENTS.md)
- **Choose a dense training recipe.** Four portable TOMLs give the model dimensions, optimizer settings, raw and model sequence lengths, and recovery boundary. [Configs](configs/)
- **Reproduce a paper result.** Find the published target, matching training presets, and available step-loss measurements. The guide works through the 3B comparison and the 270M sweep. [Reproduction guide](REPRODUCING.md)
- **Run the objective faster (optional).** A fused Triton `next_bag_loss` with the same contract as the reference: one pass over the logits, so the vocabulary head keeps plain-CE activation memory (23.5 GiB instead of 117.5 GiB at the 3B shape, 5.3 ms instead of 50.4 ms per step). Loss and gradients match the reference to float32 rounding. [Fused kernel](triton_bag_ce.py) · [Parity check and bench](bench_triton_bag_ce.py)

## Cite this work

```bibtex
@inproceedings{peng2026efficient,
  title     = {Efficient Pre-Training with Token Superposition},
  author    = {Peng, Bowen and Gigant, Théo and Quesnelle, Jeffrey},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=8td6EGze5A}
}
```
