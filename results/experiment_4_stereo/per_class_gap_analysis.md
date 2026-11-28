# Experiment 4: Stereo vs. Monocular Ablation (P10.2 / E15)

Evaluated on `data/processed/splits/standard_test.csv` (2,465 stereo pairs).

## 1. Aggregate Comparison

| Arm | Params | Epoch | Accuracy | Macro F1 | Min Class Acc | dF1 vs Stereo | Within +/-0.020 Band? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| SENSE full (stereo) | 33,565,001 | 45 | 0.9566 | 0.9398 | 0.8571 | +0.0000 | reference |
| SENSE mono (stereo off) | 22,345,545 | 42 | 0.9501 | 0.9354 | 0.8571 | -0.0044 | yes |

## 2. Per-Class Stereo vs. Monocular Gap (All 17 Classes)

Sorted by F1 difference (`stereo - mono`). `Depth candidate` marks finger-count and 
hand-orientation gestures (`one`..`five`, `backwards`, `here`) evaluated under H3.

| ID | Class | n | Depth Candidate | Stereo Acc | Mono Acc | dAcc | Stereo F1 | Mono F1 | dF1 |
|---:|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| 12 | `two` | 61 | yes | 0.9672 | 0.9180 | +0.0492 | 0.9516 | 0.8889 | +0.0627 |
| 13 | `three` | 58 | yes | 0.9138 | 0.9138 | +0.0000 | 0.9381 | 0.8760 | +0.0620 |
| 5 | `backwards` | 84 | yes | 0.9643 | 0.9286 | +0.0357 | 0.9529 | 0.9231 | +0.0299 |
| 9 | `mosaic` | 34 | no | 0.9706 | 0.9412 | +0.0294 | 0.9565 | 0.9412 | +0.0153 |
| 4 | `photo` | 139 | no | 0.9928 | 0.9784 | +0.0144 | 0.9857 | 0.9749 | +0.0108 |
| 2 | `up` | 53 | no | 0.9623 | 0.9623 | +0.0000 | 0.9533 | 0.9444 | +0.0088 |
| 16 | `true_neg` | 1079 | no | 0.9490 | 0.9398 | +0.0093 | 0.9669 | 0.9598 | +0.0072 |
| 1 | `end_comm` | 198 | no | 0.9596 | 0.9343 | +0.0253 | 0.9314 | 0.9250 | +0.0064 |
| 3 | `down` | 69 | no | 0.9565 | 0.9710 | -0.0145 | 0.9635 | 0.9571 | +0.0064 |
| 0 | `start_comm` | 273 | no | 0.9817 | 0.9853 | -0.0037 | 0.9675 | 0.9659 | +0.0016 |
| 11 | `one` | 24 | yes | 0.9167 | 0.9167 | +0.0000 | 0.8627 | 0.8627 | +0.0000 |
| 15 | `five` | 7 | yes | 0.8571 | 0.8571 | +0.0000 | 0.9231 | 0.9231 | +0.0000 |
| 10 | `num_delimiter` | 149 | no | 0.9396 | 0.9597 | -0.0201 | 0.9302 | 0.9316 | -0.0014 |
| 6 | `carry` | 108 | no | 0.9815 | 0.9907 | -0.0093 | 0.9636 | 0.9727 | -0.0091 |
| 7 | `boat` | 55 | no | 0.9636 | 0.9636 | +0.0000 | 0.9298 | 0.9550 | -0.0251 |
| 14 | `four` | 35 | yes | 0.9143 | 0.8857 | +0.0286 | 0.8889 | 0.9254 | -0.0365 |
| 8 | `here` | 39 | yes | 0.9231 | 1.0000 | -0.0769 | 0.9114 | 0.9750 | -0.0636 |

## 3. Subgroup Summary & Class-Level Observations

- Classes favouring stereo on F1: **10**; favouring mono: **5**; tied: **2**.
- Mean F1 diff across finger/hand-configuration candidates (`one`..`five`, `backwards`, `here`): **+0.0078** (accuracy diff: +0.0052).
- Mean F1 diff across remaining 10 classes: **+0.0021** (accuracy diff: +0.0031).
- Largest stereo F1 gains: `two` (+0.0627, n=61), `three` (+0.0620, n=58), `backwards` (+0.0299, n=84).
- Largest stereo F1 losses: `here` (-0.0636, n=39), `four` (-0.0365, n=35), `boat` (-0.0251, n=55).

## 4. Hypothesis H3 Verdict

**Partial / Unresolved support for H3**. Overall macro F1 shifts by **+0.0044** (accuracy +0.0065), which falls inside the +/-0.020 single-seed comparison band and therefore does not separate the two models globally. At the class level, substantial positive stereo gaps appear on two digit gestures (`two` +0.0627, `three` +0.0620) and `backwards` (+0.0299), consistent with H3's mechanism, but the pattern is mixed rather than uniform (`here` drops by -0.0636 and `four` by -0.0365 under stereo, and the subgroup mean difference on F1 is +0.0078 vs +0.0021). Consequently, H3 receives only suggestive, unresolved class-level evidence rather than statistical confirmation.
