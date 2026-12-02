# SENSE Project Documentation

Welcome to the documentation for **SENSE** (**S**tereo-**E**nhanced k**N**owledge-guided Gesture **E**ncoder) — an underwater diver gesture recognition pipeline built on the CADDY stereo-vision dataset.

## Documentation Index

| Document | Description |
|---|---|
| [Architecture](architecture.md) | Model architecture, ablation branches, enhancement preprocessing, loss function, and progressive unfreezing trainer |
| [Data & Splits](data-and-splits.md) | CADDY v2 dataset overview, manifest generation, standard & 8-fold LOSO splits, transforms, and enhancement caching |
| [Configuration & Training](configuration-and-training.md) | YAML config inheritance, experiment configs, training/evaluation CLI scripts, and pipeline invariants |
| [Experiments & Results](experiments-and-results.md) | Summary of recorded results across standard evaluation, LOSO cross-scenario study, ablations, and hyperparameter sweep |
| [Testing & Development](testing-and-development.md) | Test suite, code formatting/linting, pre-commit hooks, and reproducibility |

## Related Project Files

- [README.md](../README.md) — Quick-start setup guide and repository overview
- [Final_plan.md](../Final_plan.md) — Full phase-by-phase implementation plan
- [subplan.md](../subplan.md) — Supplementary planning notes
- [data/processed/DATASET_SCHEMA.md](../data/processed/DATASET_SCHEMA.md) — Detailed CADDY v2 CSV schema and folder layout
- [data/processed/final_checkpoint_manifest.md](../data/processed/final_checkpoint_manifest.md) — Provenance and SHA-256 verification of the frozen standard-split checkpoint
- [results/reported_artefacts.md](../results/reported_artefacts.md) — Index of thesis-ready tables, figures, and self-checks
- [notebooks/README.md](../notebooks/README.md) — Index and reading order for analysis notebooks (`00`–`07`)
