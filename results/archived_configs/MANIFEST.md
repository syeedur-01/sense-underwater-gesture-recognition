# Archived configurations for the reported results

Immutable snapshot of the merged configuration that produced each reported number.
Every file was copied from the run directory that trained the checkpoint, and every
row is tied to that checkpoint's hash and to the evaluation that used it.

Evaluations outside the reported study are not archived here (decision D25).

| Archived config | Evidence | Role | Run directory | Checkpoint | SHA-256 (prefix) | Epoch | Split | n | Accuracy | Macro F1 |
|---|---|---|---|---|---|---:|---|---:|---:|---:|
| `results/archived_configs/proposed_funie_gan.yaml` | E7 / E11 | Proposed model: stereo, FUnIE-GAN enhancement, text guidance | `runs/sense_full_lr3e-4_p3lr0.3/20261119T120231Z` | `checkpoints\sense_final_standard_split.pth` | `6F426A2FD0AC` | 45 | `standard_test.csv` | 2,465 | 0.9566 | 0.9398 |
| `results/archived_configs/baseline_resnet18.yaml` | E9 / E11 | Single-image ResNet-18 baseline | `runs/baseline_resnet18_trainer/20261121T162957Z` | `runs\baseline_resnet18_trainer\20261121T162957Z\checkpoints\best.pth` | `121A2C9521CB` | 19 | `standard_test.csv` | 2,465 | 0.9558 | 0.9329 |
| `results/archived_configs/control_backbone_matched.yaml` | E12 | Backbone-matched control at the selected recipe | `runs/control_selected_recipe/20261123T160259Z` | `runs\control_selected_recipe\20261123T160259Z\checkpoints\best.pth` | `30C18D236B7A` | 44 | `standard_test.csv` | 2,465 | 0.9465 | 0.9297 |
| `results/archived_configs/enhancement_waternet.yaml` | E14 | WaterNet enhancement arm, reported comparison | `runs/sense_waternet/20261126T221012Z` | `checkpoints\ablation_enhancement_waternet.pth` | `CDFB2BEE5D6C` | 45 | `standard_test.csv` | 2,465 | 0.9643 | 0.9481 |
| `results/archived_configs/loso_fold_1.yaml` | E13 | Cross-scenario fold 1 | `runs/loso_fold_1/20261126T044920Z` | `runs\loso_fold_1\20261126T044920Z\checkpoints\best.pth` | `A12F47982535` | 43 | `scenario_holdout_1_test.csv` | 3,041 | 0.7701 | 0.4952 |
| `results/archived_configs/loso_fold_2.yaml` | E13 | Cross-scenario fold 2 | `runs/loso_fold_2/20261126T072935Z` | `runs\loso_fold_2\20261126T072935Z\checkpoints\best.pth` | `14278EB6867C` | 40 | `scenario_holdout_2_test.csv` | 1,772 | 0.6828 | 0.4969 |
| `results/archived_configs/loso_fold_3.yaml` | E13 | Cross-scenario fold 3 | `runs/loso_fold_3/20261125T070358Z` | `runs\loso_fold_3\20261125T070358Z\checkpoints\best.pth` | `17439926EB7E` | 49 | `scenario_holdout_3_test.csv` | 3,292 | 0.7682 | 0.6019 |
| `results/archived_configs/loso_fold_4.yaml` | E13 | Cross-scenario fold 4 | `runs/loso_fold_4/20261126T103108Z` | `runs\loso_fold_4\20261126T103108Z\checkpoints\best.pth` | `194D02095E90` | 49 | `scenario_holdout_4_test.csv` | 447 | 0.4452 | 0.1416 |
| `results/archived_configs/loso_fold_5.yaml` | E13 | Cross-scenario fold 5 | `runs/loso_fold_5/20261125T103757Z` | `runs\loso_fold_5\20261125T103757Z\checkpoints\best.pth` | `2AB2FB94E297` | 46 | `scenario_holdout_5_test.csv` | 157 | 0.5350 | 0.1288 |
| `results/archived_configs/loso_fold_6.yaml` | E13 | Cross-scenario fold 6 | `runs/loso_fold_6/20261125T144922Z` | `runs\loso_fold_6\20261125T144922Z\checkpoints\best.pth` | `0FBCBEB40E10` | 48 | `scenario_holdout_6_test.csv` | 985 | 0.4893 | 0.3345 |
| `results/archived_configs/loso_fold_7.yaml` | E13 | Cross-scenario fold 7 | `runs/loso_fold_7/20261125T191245Z` | `runs\loso_fold_7\20261125T191245Z\checkpoints\best.pth` | `F9DAD0996D41` | 50 | `scenario_holdout_7_test.csv` | 628 | 0.8885 | 0.5226 |
| `results/archived_configs/loso_fold_8.yaml` | E13 | Cross-scenario fold 8 | `runs/loso_fold_8/20261126T024443Z` | `runs\loso_fold_8\20261126T024443Z\checkpoints\best.pth` | `F04E01527033` | 43 | `scenario_holdout_8_test.csv` | 6,107 | 0.6543 | 0.3974 |

## Archived file digests

| Archived config | SHA-256 |
|---|---|
| `results/archived_configs/proposed_funie_gan.yaml` | `196A4B172479EC905A3B279C5434E5B8FB456DD869D7B543F72A617DF92C56FD` |
| `results/archived_configs/baseline_resnet18.yaml` | `FC69754AE88234F4CA169D2DD40D4A027D5D09C4310B62A55B430DE35B7570DF` |
| `results/archived_configs/control_backbone_matched.yaml` | `E2843ECF4B42B576D8E99A22C02A4427A1A835836232AA876B332E3045755DBB` |
| `results/archived_configs/enhancement_waternet.yaml` | `210269FAE4D6B8E6A9CAFBC49C672CCD8442FCF76B08F707A99ABE7EA2A27BD4` |
| `results/archived_configs/loso_fold_1.yaml` | `DBCC391BC0FCC26EBA904B47F8DE092DDFC04706F6196BDDEEE8DD3386B35021` |
| `results/archived_configs/loso_fold_2.yaml` | `295A706E723C91AA836196E87C278F0A168B57471B2AF1FCF6FFC37AA9C1CBC8` |
| `results/archived_configs/loso_fold_3.yaml` | `429E93A251693896939028AC3B797FE8292B086E72FE32240EDEABCFA00745E1` |
| `results/archived_configs/loso_fold_4.yaml` | `17D5878D6BAB1D140E4AF50703BE5A77732386C8CE24ACEAB8475AE30B3A9177` |
| `results/archived_configs/loso_fold_5.yaml` | `E8E261CD698B501584B006882575B2A9A802C9BCF954CCC50E9BA06957707A62` |
| `results/archived_configs/loso_fold_6.yaml` | `DEF60AF3F58221B7C1F46A1F450279B67A893E991DA61C820354BCB29E7A8FE7` |
| `results/archived_configs/loso_fold_7.yaml` | `6BCAB4FF3A9E04C33E99DC796B595869B79F43B5ED457CD9EFB65491536E3026` |
| `results/archived_configs/loso_fold_8.yaml` | `3AAE484F03DE19221013D686516A3FC7759CEAAEB385E8708FB0461BB6E80BD6` |

## Notes

- The eight cross-scenario rows each record the configuration that trained one fold; their checkpoints are archived separately because `checkpoints/` and `runs/` are not version-controlled.
- Each ablation arm differs from the proposed configuration in exactly one key; the verification note in `results/verification_ablation_arms.md` records the comparison.
