# Experiments & Results

All evaluation outputs are stored under `results/` as JSON metrics, per-class CSVs, confusion matrices, and Markdown reports.

## 1. Standard Split Comparison (`experiment_1_standard` & `experiment_6_backbone_control`)

Evaluated on `standard_test.csv` (2,465 stereo pairs). Sources: [results/experiment_1_standard/comparison_table.csv](../results/experiment_1_standard/comparison_table.csv) and [results/experiment_6_backbone_control/comparison_table.csv](../results/experiment_6_backbone_control/comparison_table.csv).

| Arm | Parameters | Test Accuracy | Test Macro F1 | Test Min-Class Accuracy |
|---|---:|---:|---:|---:|
| **SENSE (selected configuration)** | 33,565,001 | **0.956592** | **0.939838** | **0.857143** |
| Single-image ResNet-18 baseline | 11,185,233 | 0.955781 | 0.932913 | 0.714286 |
| Backbone-matched control (`ablation_neither`) | 19,526,489 | 0.946450 | 0.929668 | 0.828571 |

The frozen SENSE checkpoint (`checkpoints/sense_final_standard_split.pth`, epoch 45) achieved **0.956383** validation macro F1 during the P7.3 hyperparameter sweep ([data/processed/final_checkpoint_manifest.md](../data/processed/final_checkpoint_manifest.md)).

## 2. Cross-Scenario Robustness (`experiment_2_cross_scenario`)

8-fold Leave-One-Scenario-Out (LOSO) evaluation across all 16,429 real stereo pairs ([results/reported_artefacts.md](../results/reported_artefacts.md)):

- **Mean fold accuracy**: `0.6542`
- **Mean present-class macro F1**: `0.5060`
- **Mean class coverage**: `0.7647`
- **Mean fold minimum-class accuracy**: `0.1380`

Per-fold reports and `statistical_summary.md` are in `results/experiment_2_cross_scenario/`.

## 3. Ablation Studies (`experiment_3` – `experiment_5`)

All four ablation arms were verified for checkpoint SHA-256, confusion-matrix totals (2,465 samples), split hash, and single-key config isolation ([results/verification_ablation_arms.md](../results/verification_ablation_arms.md)):

| Study | Arm | Epoch | Params | Test Accuracy | Test Macro F1 | Config Key Changed |
|---|---|---:|---:|---:|---:|---|
| Enhancement (`experiment_3`) | `none` | 45 | 33,565,001 | 0.963489 | 0.9557 | `data.enhancement_method` |
| Enhancement (`experiment_3`) | `waternet` | 45 | 33,565,001 | 0.964300 | 0.9481 | `data.enhancement_method` |
| Stereo (`experiment_4`) | `mono` | 42 | 22,345,545 | 0.950101 | 0.9354 | `model.stereo.enabled` |
| Text guidance (`experiment_5`) | `no_text` | 49 | 22,683,993 | 0.963895 | 0.9540 | `model.text_guidance.enabled` |

## 4. Notebooks & Reported Artefacts

- **Reported artefacts**: Generated deterministically from recorded `metrics.json` and CSV files by `scripts/make_reported_artefacts.py` (indexed in [results/reported_artefacts.md](../results/reported_artefacts.md)).
- **Analysis notebooks**: `notebooks/00_data_exploration.ipynb` through `07_final_evaluation.ipynb` read existing artefacts without re-running training or evaluation (see [notebooks/README.md](../notebooks/README.md)).
