# Reproducing the experiments

Start with the question a figure or table asks. At 3B, one TST run serves three different comparisons. In the smaller-model sweeps, several recovery runs share their first training phase. Preserving these relationships saves training time and determines which baseline belongs in each comparison. [Paper PDF](https://openreview.net/pdf?id=8td6EGze5A) · [Citation](README.md#cite-this-work)

## Find the data

| File | Contents and keys |
|---|---|
| [Main results](reproduction/main.csv) | One row per run in Tables 1 and 5, joined on model, method, and steps. Raw token quantities retain the published B/T units. Benchmark columns are percentages. Empty fields correspond to unreported or inapplicable entries. |
| [Matched comparisons](reproduction/comparisons.csv) | The constraint and both run IDs for Figure 1 and each panel of Figure 3. Both IDs join to the main results. |
| [3B controls](reproduction/controls.csv) | All rows of Tables 2–4. Select `source_table` and `setting`. Phase-one length and batch multipliers are relative to the baseline **before** grouping. Shared runs appear in each table that reports them. |
| [Sweep results](reproduction/sweeps.csv) | Every cell of Tables 6–30. Keys are table, bag size, and TST step ratio. The files preserve all 2,973 printed values and the 572 empty cells. Accuracy is a fraction here. |
| [Sweep run map](reproduction/sweep-runs.csv) | Each published model, duration, weighting, bag size, and ratio with a measured value maps to phase presets, a branch step, and table numbers. Uniform and weighted grids share their ordinary baseline. |
| [Preset catalog](reproduction/presets.csv) and [shared fields](reproduction/preset-defaults.json) | Join phase references on `preset_id`. The 544 entries contain the optimization and sequence settings for the published sweep points, selected learning rates, seed check, and matched dense controls. Shared fields apply to every row. A blank superposition factor denotes ordinary token-level training. |
| [Figure 3 data coverage](reproduction/artifacts.csv) | One row for each included curve segment, with its paper run ID, preset ID, first and last observed optimizer step, and number of measurements. |
| [3B logged losses](reproduction/figure3-loss.csv.gz) | Step and loss observations keyed by paper run and phase preset. |

## Figure 3 worked example

Use `3b-tst-20000` in all three panels. Start with the [3B recipe](configs/3b-20k.toml), run 6,000 updates with bags of six, then resume for 14,000 ordinary updates. The published final loss is 2.676 after 105B raw tokens and 247 B200-hours.

| Hold fixed | Baseline run ID and preset ID | Raw tokens | B200-hours | Published loss |
|---|---|---:|---:|---:|
| Compute, panel (a) | `3b-baseline-20000` | 42B | 247 | 2.753 |
| Approximately equal loss, panel (b) | `3b-baseline-36000` | 75B | 443 | 2.677 |
| Data, panel (c) | `3b-baseline-50000` | 105B | 622 | 2.640 |

The equal-data baseline achieves a lower final loss and takes more compute. For a curve comparison, use the recorded steps. The 20k baseline and TST logs begin at update 2. The matched 36k and 50k logs resume at 34,001 and 18,001 respectively. Earlier points for those curves have unverified ancestry and are absent from the extract. The final logged 50k loss is 2.6457 and the paper reports 2.640. The publication's smoothing or aggregation window was not established. Use the table values as published targets and the log values to study training dynamics.

## Reproduce the 270M sweep

1. In the sweep run map select `model=270m`, `total_steps=20000`, and `weighting=uniform`. This gives 151 settings: one baseline and 15 bag sizes (2 through 16) at ten positive ratios (0.1 through 1.0).
2. Train one superposition parent per bag size. Keep its full checkpoints every 2,000 steps. At each ratio below one, resume standard training from the corresponding checkpoint and finish at update 20,000. For example, the `6x` parent branches at 6,000 for `r=0.3` and 8,000 for `r=0.4`. At `r=1` the run ends in superposition. Its logged bag objective has a different scale from post-recovery next-token loss.
3. Compare final loss with Table 6 and downstream scores with Tables 10–16. For `s=6, r=0.3`, Table 6 gives **3.1423**. Table 13 gives HellaSwag **0.3856**. Tables 1 and 5 print the corresponding values as 3.142 and 38.6%. Preserve each table's precision when checking other runs, too.
4. For Figure 5, take the arithmetic mean of ARC-Challenge, ARC-Easy, BoolQ, HellaSwag, OpenBookQA, PIQA, and WinoGrande for the same run. Require all seven scores. The published grids extend beyond the plotted axes. Figures 4, 5, 8, and 11 show a subset of settings.

For example, this query prints the published measurements for the worked point using the Python standard library.

```python
import csv

with open("reproduction/sweeps.csv", newline="") as data:
    for row in csv.DictReader(data):
        if (row["model"], row["total_steps"], row["weighting"],
            row["bag_size"], row["tst_step_ratio"]) == ("270m", "20000", "uniform", "6", "0.3"):
            print(row["source_table"], row["metric"], row["value"])
```

## Experiment index

| Paper location | Experiment and reproduction target |
|---|---|
| Figure 1, Tables 1 and 5 | **MoE scaling.** Qwen3-like model with 10B total and 1B active parameters, 50/50 FineWeb-Edu and DCLM, 8M token positions per step, LR 3e-4. TST uses bags of 16 for 12,483 of 49,983 steps. Compare with 125,000 baseline steps. Published costs are 4,768 and 12,311 B200-hours. Available evidence covers the published settings and endpoints. |
| Figure 2, §3, Appendix A | **Method diagram.** Implement contiguous input bags, a single output distribution, and a left shift of the next-token labels by an additional `s−1`. The snippets and porting guide include a hand-checkable example. |
| Figure 3, Tables 1 and 5 | **Dense scaling and matched comparisons.** Use the 3B worked example above. Use the other rows of the main results for 270M at 20k and 100k steps and 600M at 20k. Models use DCLM, the Llama tokenizer, and untied embeddings. |
| Figures 4, 5 and 11, Tables 6–8 and 10–30 | **Bag size and switch point.** Hold model, optimizer, global batch, and total steps fixed within each grid. Vary `s` and `r`. Use Table 6 and Tables 10–16 for 270M short, Table 7 and Tables 17–23 for 270M long, and Table 8 and Tables 24–30 for 600M. Figure 11 selects HellaSwag and ARC-Easy. |
| Table 2 | **Raw context, batch size, and data budget.** Reproduce the phase-one multipliers row by row. The longer-input and larger-batch TST variants reach 2.676 and 2.675. The data-matched 20k TST control reaches 2.717 in 199 B200-hours. The corresponding 3B presets are labeled `tst-sequence`, `tst-batch`, and `tst-fixed-data`, each with a phase-one and recovery row. |
| Figure 6, §5.2 | **Input and output ablations.** Use `s=4, r=0.5`. Input-only averages each input bag and predicts one next token. Output-only processes individual input tokens and predicts the next bag. Full TST combines both operations. Compare all three with the baseline during recovery. Exact run-to-log assignments for this plot remain unverified. |
| Table 3 | **Representation continuity.** At step 6,000, reinitialize the 3B input embedding and output head, then continue ordinary training to 20k. The result is 2.938, compared with 2.676 when both matrices are retained. Use preset `3b-reinitialized-recovery`. |
| Figure 7, Appendix B | **Learning-rate sweeps.** The selected rates for 270M short, 270M long, and 600M short are 0.002, 0.002, and 0.001 respectively. These settings are in the `learning-rate` family. The plot is the source for the other sweep points. |
| Figures 8–9, Appendix D, Tables 8–9 | **Loss weighting.** Apply a weight to each target offset's CE, divide by the sum of weights, and retain the same next-bag alignment. For one-based offset `i`, Figure 8 compares uniform with `1/i` on 600M at 20k. Select `weighting=inverse_rank` for Table 9. Figure 9 compares uniform, inverse rank, exponential `exp(−i)`, and first-target-only weights for bags of 4 and 16. Exact Figure 9 log assignments remain unverified. |
| Figure 10, Appendix D | **Mutual information.** Estimate token-pair mutual information in DCLM as a function of token distance `d`. The published fit is `3.63 + 1.35 × d^(−1.25)`. The underlying sampled pairs, estimator settings, and raw curve were unavailable. |
| Table 4, Appendix E | **Optimizer control.** Repeat 3B baseline and TST with Muon on the transformer matrices and AdamW on embeddings, output, and normalization parameters. The authors retained Torch's default Newton–Schulz steps and coefficients. Compare Muon baseline 2.731 against Muon TST 2.649. The catalog contains AdamW presets; the exact Muon launch configuration remains unverified. |
| Appendix E, seed check | **Baseline variation.** Sixteen 270M baseline runs at 20k steps yield a reported mean final loss of 3.2144 and standard deviation of 0.0040. Select the `baseline-seeds` family for the dataset seeds. The corresponding TST result is a single run. |

Appendix C.2 also describes an alternative objective, the negative log of the total softmax probability on the target bag. Section 3.2 mentions hinge and binary cross-entropy trials. The paper gives qualitative comparisons for these variants, without a grid of numeric targets.

## Match measurement conventions

- **Token and compute budgets.** In the standard dense recipes each update processes 1,024 sequences of 2,048 model positions globally. Phase one consumes `s` raw tokens per position. At fixed length and batch during recovery, the raw-data multiplier across the run is `1 + r × (s − 1)` for the main recipe. Use the phase-specific batch and raw length directly for Table 2. B200-hours are aggregate GPU-hours.
- **Loss.** The post-recovery metric is ordinary next-token training cross-entropy. Phase-one logs use the bag objective. Preserve the transition when drawing a curve. The published grids and main tables occasionally differ beyond ordinary rounding, for example Table 8 prints 2.9439 for 600M at `s=6, r=0.3` while Table 1 prints 2.943. Both source values are retained.
- **Downstream evaluation.** Evaluate final checkpoints with EleutherAI's lm-evaluation-harness at zero shots. Use `acc_norm,none` for ARC-C, ARC-E, HellaSwag, OpenBookQA, and PIQA, and `acc,none` for BoolQ and WinoGrande. The 3B MMLU evaluation used continuation subtasks. The exact historical harness revision remains unverified.
- **Preset discrepancies.** The larger-batch and fixed-data TST phase-one presets use raw length 2,046, divisible by six, for the paper's nominal 1× length of 2,048. For Table 2's longer-context baseline, use the published 6× raw length and 1/6× global batch. The exact training preset for that row remains unverified.

The published numbers come from the supplied 34-page NeurIPS paper (PDF SHA-256 `e147251ef97fa802f9c8f7f60817a397139445d5e91f83cafc9d90b9524340c6`). Run and preset identifiers in these files describe experiments within the paper. [Porting guide](AGENTS.md)
