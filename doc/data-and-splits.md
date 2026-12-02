# Data & Splits

## 1. CADDY v2 Dataset

SENSE trains and evaluates on the **CADDY** (*Cognitive Autonomous Diving Buddy*) underwater diver-gesture stereo dataset (`CADDY_gestures_complete_v2_release`).

- **Real stereo pairs only**: Although the release includes synthetic distorted copies, the pipeline filters to `synthetic == 0`.
- **Total real stereo pairs**: **16,429**
  - Positive pairs: **9,239** across **16** gesture classes (`label_id` 0–15)
  - Negative pairs (`true_neg`): **7,190** (`label_id` -1 in raw CSV, mapped to class index 16 in the 17-class setup)
- **Scenarios**: **8** distinct underwater diving environments (`biograd-A`, `biograd-B`, `biograd-C`, `brodarski-A`, `brodarski-B`, `brodarski-C`, `brodarski-D`, `genova-A`).

For full CSV column definitions and extracted folder layout, see [data/processed/DATASET_SCHEMA.md](../data/processed/DATASET_SCHEMA.md).

## 2. Dataset Verification & Split Generation

1. **Verify raw dataset integrity**:
   ```bash
   python scripts/verify_dataset.py
   ```
2. **Generate canonical manifest and splits**:
   ```bash
   python scripts/generate_splits.py
   ```

This produces `data/processed/manifest.csv` and split CSVs under `data/processed/splits/` (git-ignored, deterministic with `SEED=42`):

| Split | Files | Composition |
|---|---|---|
| Standard (70 / 15 / 15) | `standard_train.csv`, `standard_val.csv`, `standard_test.csv` | 11,499 train / 2,465 val / 2,465 test pairs |
| LOSO Cross-Scenario (8 folds) | `scenario_holdout_{1..8}_train.csv`, `_val.csv`, `_test.csv` | Each fold holds out 1 scenario for test and splits the remaining 7 scenarios into train/val |

## 3. DataLoader & Transforms (`src/data/`)

- [src/data/caddy_dataset.py](../src/data/caddy_dataset.py) provides `CaddyStereoDataset` and `get_dataloader()`.
- [src/data/transforms.py](../src/data/transforms.py) implements **stereo-consistent** training and evaluation transforms at `image_size: 224` (selected via VRAM probe in `results/vram_probe.md` to fit comfortably within 8 GB VRAM).
- [src/data/splits.py](../src/data/splits.py) handles manifest construction and stratified/LOSO split generation.

## 4. Caching Enhanced Images

To avoid running FUnIE-GAN or WaterNet on the fly during every epoch, pre-cache enhanced images with:

```bash
python scripts/cache_enhanced_images.py
```

Cached outputs are stored under `data/processed/enhanced/` (configured via `ENHANCED_CACHE_DIR` in `.env`). See [data/processed/enhancement_report.md](../data/processed/enhancement_report.md) for details.
