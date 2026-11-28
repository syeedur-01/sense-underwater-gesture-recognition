# Experiment 3: Underwater Image Enhancement Ablation (P10.1 / E14)

> **Protocol note:** All three arms were trained on the standard training split and
> evaluated on `data/processed/splits/standard_test.csv` (2,465 stereo pairs).
> Per-scenario metrics below group `standard_test.csv` by `scenario` — this measures
> within-distribution per-scenario behaviour, **not** Leave-One-Scenario-Out (LOSO)
> cross-scenario generalisation.

## 1. Standard Test Set Summary

| Arm | Epoch | Accuracy | Macro F1 | Min Class Acc | dF1 vs `none` | Within +/-0.020 Band? |
|---|---:|---:|---:|---:|---:|:---:|
| SENSE no enhancement (`none`) | 45 | 0.9635 | 0.9557 | 0.8571 | +0.0000 | baseline |
| SENSE WaterNet (`waternet`) | 45 | 0.9643 | 0.9481 | 0.8571 | -0.0076 | yes |
| SENSE full (`funie_gan`) | 45 | 0.9566 | 0.9398 | 0.8571 | -0.0159 | yes |

## 2. Per-Scenario Breakdown (Standard Test Partition Grouped by Scenario)

| Scenario | n | Classes | Acc (`none`) | Acc (`funie_gan`) | dAcc (`funie - none`) | Acc (`waternet`) | F1 (`none`) | F1 (`funie_gan`) | F1 (`waternet`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `biograd-A` | 447 | 17/17 | 0.9463 | 0.9463 | +0.0000 | 0.9374 | 0.8757 | 0.8687 | 0.8914 |
| `biograd-B` | 253 | 17/17 | 0.9447 | 0.9170 | -0.0277 | 0.9368 | 0.9080 | 0.8596 | 0.8754 |
| `biograd-C` | 504 | 15/17 | 0.9702 | 0.9722 | +0.0020 | 0.9762 | 0.9606 | 0.9591 | 0.9697 |
| `brodarski-A` | 64 | 7/17 | 0.9531 | 0.9531 | +0.0000 | 0.9688 | 0.9748 | 0.9451 | 0.9619 |
| `brodarski-B` | 23 | 9/17 | 0.9565 | 0.8696 | -0.0870 | 0.9130 | 0.8519 | 0.6222 | 0.7556 |
| `brodarski-C` | 144 | 10/17 | 0.9722 | 0.9722 | +0.0000 | 0.9722 | 0.9810 | 0.9810 | 0.9834 |
| `brodarski-D` | 95 | 10/17 | 0.9684 | 0.9684 | +0.0000 | 0.9684 | 0.9792 | 0.9883 | 0.9693 |
| `genova-A` | 935 | 17/17 | 0.9722 | 0.9626 | -0.0096 | 0.9775 | 0.9691 | 0.9459 | 0.9740 |

## 3. Paired Statistical Tests Across 8 Scenarios (E17)

| Comparison | n | Mean Diff | SD Diff | Shapiro p | Selected Test | Paired-t p | Wilcoxon p | Sig (alpha=0.05) |
|---|---:|---:|---:|---:|---|---:|---:|:---:|
| Accuracy: `funie_gan - none` | 8 | -0.0153 | 0.0306 | 0.0004 | wilcoxon | 0.2006 | 0.2500 | No |
| Present-class Macro F1: `funie_gan - none` | 8 | -0.0413 | 0.0784 | 0.0004 | wilcoxon | 0.1797 | 0.0781 | No |
| Accuracy: `waternet - none` | 8 | -0.0042 | 0.0177 | 0.0621 | paired_t | 0.5267 | 0.6875 | No |

**Widening-gap correlation (difficulty = `1 - acc_none` vs `acc_funie_gan - acc_none`):**
- Spearman rho = -0.3044, p = 0.4635
- Pearson r = -0.2744, p = 0.5108

## 4. Hypothesis H2 Verdict

**Reject H2**. On the standard test partition, unenhanced inputs (`none`, macro F1 0.9557, accuracy 0.9635) actually outperform FUnIE-GAN (macro F1 0.9398, accuracy 0.9566), though the macro-F1 difference (-0.0159) lies inside the +/-0.020 single-seed band. WaterNet achieves higher accuracy (0.9643) than both, with macro F1 0.9481. Across the 8 scenario subsets, FUnIE-GAN shows neither a statistically significant mean gain (paired test p = 0.2500) nor a significant widening gap on harder scenarios (Spearman rho = -0.3044, p = 0.4635).
