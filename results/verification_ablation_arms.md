# Verification of the ablation arm evaluations

Checks performed against each arm's recorded provenance and its checkpoint on disk:
checkpoint SHA-256, confusion-matrix total, recomputed accuracy, evaluated split hash,
and the number of configuration keys differing from the selected configuration.

Reference configuration: `runs/sense_full_lr3e-4_p3lr0.3/20261119T120231Z/config.yaml`.

## Summary

| Arm | Epoch | Params | Test macro F1 | Checkpoint hash | Matrix total | Accuracy (recomputed / recorded) | Split hash | Config keys differing |
|---|---:|---:|---:|:---:|---:|---|:---:|---:|
| Enhancement: `none` | 45 | 33,565,001 | 0.9557 | match | 2,465 | 0.963489 / 0.963489 (match) | match | 1 |
| Enhancement: `waternet` | 45 | 33,565,001 | 0.9481 | match | 2,465 | 0.964300 / 0.964300 (match) | match | 1 |
| Stereo: `mono` | 42 | 22,345,545 | 0.9354 | match | 2,465 | 0.950101 / 0.950101 (match) | match | 1 |
| Text guidance: `no_text` | 49 | 22,683,993 | 0.9540 | match | 2,465 | 0.963895 / 0.963895 (match) | match | 1 |

## Per-arm detail

### Enhancement: `none`

- Checkpoint: `checkpoints/ablation_enhancement_none.pth`
- Run directory: `runs/sense_no_enhancement/20261126T194203Z`
- Seed: 42
- Checkpoint SHA-256: `CAB1585A95E9E750C89617C3E8AD259B5EF2E1830535581D7B3AF058535B7DCE`
- Confusion matrix: 2,465 samples, recorded 2,465
- Configuration keys differing from the selected configuration: `data.enhancement_method`

### Enhancement: `waternet`

- Checkpoint: `checkpoints/ablation_enhancement_waternet.pth`
- Run directory: `runs/sense_waternet/20261126T221012Z`
- Seed: 42
- Checkpoint SHA-256: `CDFB2BEE5D6CA8258E28C6575A1EB29C32708095C2FAD0AE4EB6436730689342`
- Confusion matrix: 2,465 samples, recorded 2,465
- Configuration keys differing from the selected configuration: `data.enhancement_method`

### Stereo: `mono`

- Checkpoint: `checkpoints/ablation_stereo_mono.pth`
- Run directory: `runs/sense_mono/20261127T005303Z`
- Seed: 42
- Checkpoint SHA-256: `979B8DBFEBE55ECAD61059A3467264B97E19CD908E6FDBC10E6BB2F0B8A1260F`
- Confusion matrix: 2,465 samples, recorded 2,465
- Configuration keys differing from the selected configuration: `model.stereo.enabled`

### Text guidance: `no_text`

- Checkpoint: `checkpoints/ablation_text_guidance_none.pth`
- Run directory: `runs/sense_no_text/20261127T024958Z`
- Seed: 42
- Checkpoint SHA-256: `A158EDC56D4274C044BCF1688A369163160CCD3766D68F257241D8860DC401E6`
- Confusion matrix: 2,465 samples, recorded 2,465
- Configuration keys differing from the selected configuration: `model.text_guidance.enabled`

## Verdict

All five checks pass for all four arms: every checkpoint hash matches its recorded provenance, every confusion matrix reproduces its recorded accuracy, every evaluation used the recorded split, and every arm differs from the selected configuration in exactly one key.
