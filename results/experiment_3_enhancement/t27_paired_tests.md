# T27 - Paired statistical tests for the enhancement comparison

WaterNet minus FUnIE-GAN across the eight standard-split scenario groups.
A Shapiro-Wilk test selected the paired test per comparison: the t-test where
normality was not rejected, the Wilcoxon signed-rank test otherwise.

| Comparison | n | Mean difference | SD | Shapiro-Wilk p | Test | p | Significant | Higher | Tied | Lower |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| Accuracy: waternet - funie_gan | 8 | +0.0111 | 0.0163 | 0.4244 | paired_t | 0.0952 | no | 5 | 2 | 1 |
| Present-class macro F1: waternet - funie_gan | 8 | +0.0263 | 0.0456 | 0.0040 | wilcoxon | 0.0781 | no | 7 | 0 | 1 |

Source: `results/experiment_3_enhancement/paired_tests_reported.csv`.
