# Testing & Development

## 1. Running the Test Suite

Unit and smoke tests live in `tests/`:

```bash
# Environment & CUDA smoke tests
pytest tests/test_env_smoke.py -v

# Full test suite
pytest tests/ -v

# Skip slow tests (configured via pyproject.toml marker)
pytest tests/ -m "not slow" -v
```

### Test Modules

| File | Coverage |
|---|---|
| `tests/test_env_smoke.py` | CUDA, PyTorch, `timm`, and `sentence-transformers` smoke checks |
| `tests/test_configs.py` | YAML config loading and `_base_` inheritance |
| `tests/test_data.py` | `CaddyStereoDataset`, transforms, and split integrity |
| `tests/test_enhancers.py` | FUnIE-GAN and WaterNet enhancement wrappers |
| `tests/test_models.py` | `SENSE` forward pass, shapes, and ablation mode switches |
| `tests/test_text_prompts.py` | `GestureTextEncoder` class names and prompt overrides |
| `tests/test_training_step.py` | `SenseLoss`, `Trainer`, and progressive unfreezing |
| `tests/test_lr_and_checkpoint.py` | LR scaling, scheduler, and checkpoint save/load |
| `tests/test_metrics.py` | Accuracy, macro F1, min-class accuracy, and confusion matrices |
| `tests/test_ablation.py` | Ablation comparison tables and statistical test helpers |

## 2. Code Style & Pre-Commit

Formatting and linting rules are defined in [pyproject.toml](../pyproject.toml) and [.pre-commit-config.yaml](../.pre-commit-config.yaml):

- **Black**: `line-length = 100`
- **Ruff**: `line-length = 100`, rules `E`, `F`, `I` (ignoring `E501`, `E402`)

```bash
# Auto-format and lint
black .
ruff check . --fix

# Run all pre-commit hooks
pre-commit run --all-files
```

## 3. Reproducibility

- All training, split generation, and evaluation scripts read `SEED` (default `42`) via `src/utils/seed.py`.
- Exact pinned package versions are recorded in `requirements-lock.txt` (generated via `scripts/freeze_environment.py`).
- Historical configs for published runs are archived in `results/archived_configs/` (see [results/archived_configs/MANIFEST.md](../results/archived_configs/MANIFEST.md)).
