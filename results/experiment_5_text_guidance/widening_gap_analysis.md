# Experiment 5: Text Guidance Ablation & Widening-Gap Analysis (P10.3 / E16)

> **Protocol note:** Both arms were trained on the standard training split and evaluated on
> `data/processed/splits/standard_test.csv` (2,465 stereo pairs). Per-scenario rows below
> group `standard_test.csv` by `scenario` — this measures within-distribution per-scenario
> behaviour, **not** LOSO cross-scenario robustness.

## 1. Standard Test Set Summary

| Arm | Params | Epoch | Accuracy | Macro F1 | Min Class Acc | dF1 vs `full` | Within +/-0.020 Band? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| SENSE full (text guidance) | 33,565,001 | 45 | 0.9566 | 0.9398 | 0.8571 | +0.0000 | reference |
| SENSE no_text (text guidance off) | 22,683,993 | 49 | 0.9639 | 0.9540 | 0.8571 | +0.0142 | yes |

## 2. Per-Scenario Breakdown (Standard Test Partition Grouped by Scenario)

| Scenario | n | Classes | Acc (`no_text`) | Acc (`full`) | dAcc (`full - no_text`) | F1 (`no_text`) | F1 (`full`) | dF1 (`full - no_text`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `biograd-A` | 447 | 17/17 | 0.9642 | 0.9463 | -0.0179 | 0.9137 | 0.8687 | -0.0451 |
| `biograd-B` | 253 | 17/17 | 0.9209 | 0.9170 | -0.0040 | 0.8706 | 0.8596 | -0.0110 |
| `biograd-C` | 504 | 15/17 | 0.9702 | 0.9722 | +0.0020 | 0.9608 | 0.9591 | -0.0017 |
| `brodarski-A` | 64 | 7/17 | 0.9688 | 0.9531 | -0.0156 | 0.9501 | 0.9451 | -0.0050 |
| `brodarski-B` | 23 | 9/17 | 0.8696 | 0.8696 | +0.0000 | 0.7175 | 0.6222 | -0.0952 |
| `brodarski-C` | 144 | 10/17 | 0.9792 | 0.9722 | -0.0069 | 0.9846 | 0.9810 | -0.0036 |
| `brodarski-D` | 95 | 10/17 | 0.9684 | 0.9684 | +0.0000 | 0.9832 | 0.9883 | +0.0051 |
| `genova-A` | 935 | 17/17 | 0.9711 | 0.9626 | -0.0086 | 0.9587 | 0.9459 | -0.0128 |

## 3. Paired Statistical Tests Across 8 Scenarios (E17)

| Comparison | n | Mean Diff | SD Diff | Shapiro p | Selected Test | Paired-t p | Wilcoxon p | Sig (alpha=0.05) |
|---|---:|---:|---:|---:|---|---:|---:|:---:|
| Accuracy: `full - no_text` | 8 | -0.0064 | 0.0074 | 0.3772 | paired_t | 0.0444 | 0.0625 | Yes |
| Present-class Macro F1: `full - no_text` | 8 | -0.0212 | 0.0335 | 0.0066 | wilcoxon | 0.1173 | 0.0547 | No |

**Widening-gap correlation (difficulty = `1 - acc_no_text` vs `acc_full - acc_no_text`):**
- Spearman rho = 0.1317, p = 0.7558
- Pearson r = 0.3589, p = 0.3826

## 4. Hypothesis H4 Verdict

**Reject H4**. On the standard test partition, the visual-only fallback (`no_text`, accuracy 0.9639, macro F1 0.9540) outperforms the text-guided full model (accuracy 0.9566, macro F1 0.9398) by +0.0142 macro F1 (inside the +/-0.020 single-seed band), with identical minimum class accuracy (0.8571). Across the 8 scenario subsets, text guidance shows a negative mean accuracy difference (-0.0064, paired_t p = 0.0444; Wilcoxon p = 0.0625) rather than a gain and does not widen positively on harder scenarios (Spearman rho = 0.1317, p = 0.7558).
