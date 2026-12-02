# Configuration & Training Reference

## 1. Environment & Path Resolution

Centralized path and environment loading lives in [src/config.py](../src/config.py). Copy `.env.example` to `.env` at the repository root to configure:

- `CADDY_ROOT`, `CADDY_CSV_POSITIVES`, `CADDY_CSV_NEGATIVES`
- `ENHANCED_CACHE_DIR`, `SPLITS_DIR`
- `FUNIE_GAN_WEIGHTS`, `WATERNET_WEIGHTS`
- `RUNS_DIR`, `CHECKPOINTS_DIR`
- `SEED` (default `42`), `DEVICE` (default `cuda`)

## 2. YAML Config Inheritance

Configs in `configs/` support recursive inheritance via `_base_` (`load_merged_config` in [src/config.py](../src/config.py)). Child configs deep-merge overrides on top of [configs/base.yaml](../configs/base.yaml) or [configs/sense_full.yaml](../configs/sense_full.yaml).

### Available Configs (`configs/`)

| Config | Purpose |
|---|---|
| `base.yaml` | Shared default hyperparameters, 3-phase unfreezing schedule, and logging settings |
| `sense_full.yaml` | Primary SENSE recipe (EfficientNet-B4 stereo, FUnIE-GAN, sentence-BERT, `base_lr=3e-4`, `phase3.lr_scale=0.3`) |
| `sense_no_enhancement.yaml` | Ablation: `data.enhancement_method: none` |
| `sense_waternet.yaml` | Ablation: `data.enhancement_method: waternet` |
| `sense_mono.yaml` | Ablation: `model.stereo.enabled: false` |
| `sense_no_text.yaml` | Ablation: `model.text_guidance.enabled: false` |
| `sense_neither.yaml` | Ablation: mono + no text guidance |
| `control_selected_recipe.yaml` | Backbone-matched control (`efficientnet_b4`, mono, no text, selected recipe) |
| `baseline_resnet18_trainer.yaml` | Single-image ResNet-18 baseline trained via `scripts/train.py` |
| `baseline_transfer_learning.yaml` | Phase 4 standalone baseline transfer learning config |
| `loso_fold_1.yaml` … `loso_fold_8.yaml` | 8 Leave-One-Scenario-Out cross-scenario configs |
| `sense_full_lr1e-3.yaml`, `sense_full_lr3e-4.yaml`, `sense_full_lr3e-4_p3lr0.1.yaml`, `sense_full_lr3e-4_p3lr0.3.yaml` | Historical Phase 7.3 hyperparameter sweep configs |

## 3. CLI Scripts (`scripts/`)

### Setup & Data Preparation

```bash
python scripts/check_env.py              # Verify Python, PyTorch, CUDA, and VRAM
python scripts/verify_dataset.py         # Audit CADDY raw dataset files and CSVs
python scripts/generate_splits.py        # Build manifest.csv and standard + LOSO splits
python scripts/run_eda.py                # Compute exploratory data analysis artefacts
python scripts/run_split_validation.py   # Validate split class balance and zero leakage
python scripts/cache_enhanced_images.py  # Pre-compute FUnIE-GAN / WaterNet enhanced images
```

### Training

```bash
# Train primary SENSE model
python scripts/train.py --config configs/sense_full.yaml

# Override epochs (e.g. 1-epoch smoke test) or experiment name
python scripts/train.py --config configs/sense_full.yaml --epochs 1 --experiment-name smoke_test

# Resume from a checkpoint
python scripts/train.py --config configs/sense_full.yaml --resume runs/<exp>/<timestamp>/checkpoints/last.pth
```

`scripts/train.py` writes run logs, TensorBoard events, merged `config.yaml`, and checkpoints to `runs/{experiment_name}/{timestamp}/`.

> **Invariant:** `scripts/train.py` only ever reads `split_train` and `split_val`. It never reads or writes any test-split CSV.

### Evaluation & Experiment Runners

```bash
# Evaluate a frozen checkpoint on a held-out test split (model architecture is read from checkpoint)
python scripts/evaluate.py \
    --checkpoint checkpoints/sense_final_standard_split.pth \
    --split data/processed/splits/standard_test.csv \
    --output results/experiment_1_standard

# Run 8-fold LOSO cross-scenario evaluation and aggregation
python scripts/run_cross_scenario.py --skip-existing

# Run ablation evaluations and statistical comparisons
python scripts/run_ablation.py --skip-existing

# Regenerate thesis-ready tables and figures from recorded results
python scripts/make_reported_artefacts.py
```

> **Invariant:** `scripts/evaluate.py` has no `--config` flag because every checkpoint embeds its merged training config. It also rejects any `*_val.csv` split path to prevent accidental validation-set evaluation.
