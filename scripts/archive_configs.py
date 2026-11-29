"""scripts/archive_configs.py
==========================
Freeze the exact merged configuration behind every reported number into
``results/archived_configs/`` and write a manifest that ties each file to its run
directory, checkpoint and evaluation.

The archive is an immutable snapshot: the working ``configs/`` directory evolves, this
one does not. Re-running the script overwrites the archive with the same content, which
is the intended behaviour while the reported set is unchanged.

Reported runs only. The evaluations outside the reported study (decision D25) are not
archived here.

Usage (from the project root, venv active):
    python scripts/archive_configs.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "results" / "archived_configs"

#: (archived name, run directory, evaluation directory, evidence identifier, role)
REPORTED_RUNS: list[tuple[str, str, str, str, str]] = [
    (
        "proposed_funie_gan",
        "runs/sense_full_lr3e-4_p3lr0.3/20261119T120231Z",
        "results/experiment_1_standard",
        "E7 / E11",
        "Proposed model: stereo, FUnIE-GAN enhancement, text guidance",
    ),
    (
        "baseline_resnet18",
        "runs/baseline_resnet18_trainer/20261121T162957Z",
        "results/experiment_1_standard/baseline",
        "E9 / E11",
        "Single-image ResNet-18 baseline",
    ),
    (
        "control_backbone_matched",
        "runs/control_selected_recipe/20261123T160259Z",
        "results/experiment_1_standard/control",
        "E12",
        "Backbone-matched control at the selected recipe",
    ),
    (
        "enhancement_waternet",
        "runs/sense_waternet/20261126T221012Z",
        "results/experiment_3_enhancement/waternet",
        "E14",
        "WaterNet enhancement arm, reported comparison",
    ),
    (
        "loso_fold_1",
        "runs/loso_fold_1/20261126T044920Z",
        "results/experiment_2_cross_scenario/fold_1",
        "E13",
        "Cross-scenario fold 1",
    ),
    (
        "loso_fold_2",
        "runs/loso_fold_2/20261126T072935Z",
        "results/experiment_2_cross_scenario/fold_2",
        "E13",
        "Cross-scenario fold 2",
    ),
    (
        "loso_fold_3",
        "runs/loso_fold_3/20261125T070358Z",
        "results/experiment_2_cross_scenario/fold_3",
        "E13",
        "Cross-scenario fold 3",
    ),
    (
        "loso_fold_4",
        "runs/loso_fold_4/20261126T103108Z",
        "results/experiment_2_cross_scenario/fold_4",
        "E13",
        "Cross-scenario fold 4",
    ),
    (
        "loso_fold_5",
        "runs/loso_fold_5/20261125T103757Z",
        "results/experiment_2_cross_scenario/fold_5",
        "E13",
        "Cross-scenario fold 5",
    ),
    (
        "loso_fold_6",
        "runs/loso_fold_6/20261125T144922Z",
        "results/experiment_2_cross_scenario/fold_6",
        "E13",
        "Cross-scenario fold 6",
    ),
    (
        "loso_fold_7",
        "runs/loso_fold_7/20261125T191245Z",
        "results/experiment_2_cross_scenario/fold_7",
        "E13",
        "Cross-scenario fold 7",
    ),
    (
        "loso_fold_8",
        "runs/loso_fold_8/20261126T024443Z",
        "results/experiment_2_cross_scenario/fold_8",
        "E13",
        "Cross-scenario fold 8",
    ),
]


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def archive_one(
    name: str,
    run_dir: str,
    eval_dir: str,
    evidence: str,
    role: str,
) -> dict[str, Any]:
    """Copy one run's merged config into the archive and collect its provenance."""
    source = ROOT / run_dir / "config.yaml"
    metrics_path = ROOT / eval_dir / "metrics.json"
    for path in (source, metrics_path):
        if not path.exists():
            raise SystemExit(f"Missing required artefact: {path}")

    destination = ARCHIVE / f"{name}.yaml"
    shutil.copyfile(source, destination)

    bundle = json.loads(metrics_path.read_text(encoding="utf-8"))
    provenance = bundle["provenance"]
    metrics = bundle["metrics"]

    return {
        "name": name,
        "archived": destination.relative_to(ROOT).as_posix(),
        "config_sha256": sha256(destination),
        "source_run": run_dir,
        "evidence": evidence,
        "role": role,
        "checkpoint": provenance["checkpoint_path"],
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "epoch": int(provenance["checkpoint_epoch"]),
        "parameters": int(provenance["parameters"]),
        "split": Path(provenance["split_path"]).name,
        "n_samples": int(provenance["n_samples"]),
        "accuracy": float(metrics["overall_accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
    }


def render(rows: list[dict[str, Any]]) -> str:
    """Render the archive manifest as Markdown."""
    lines = [
        "# Archived configurations for the reported results",
        "",
        "Immutable snapshot of the merged configuration that produced each reported number.",
        "Every file was copied from the run directory that trained the checkpoint, and every",
        "row is tied to that checkpoint's hash and to the evaluation that used it.",
        "",
        "Evaluations outside the reported study are not archived here (decision D25).",
        "",
        "| Archived config | Evidence | Role | Run directory | Checkpoint | SHA-256 (prefix) | "
        "Epoch | Split | n | Accuracy | Macro F1 |",
        "|---|---|---|---|---|---|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['archived']}` | {r['evidence']} | {r['role']} | `{r['source_run']}` | "
            f"`{r['checkpoint']}` | `{r['checkpoint_sha256'][:12]}` | {r['epoch']} | "
            f"`{r['split']}` | {r['n_samples']:,} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |"
        )

    lines += [
        "",
        "## Archived file digests",
        "",
        "| Archived config | SHA-256 |",
        "|---|---|",
    ]
    for r in rows:
        lines.append(f"| `{r['archived']}` | `{r['config_sha256']}` |")

    lines += [
        "",
        "## Notes",
        "",
        "- The eight cross-scenario rows each record the configuration that trained one fold; "
        "their checkpoints are archived separately because `checkpoints/` and `runs/` are not "
        "version-controlled.",
        "- Each ablation arm differs from the proposed configuration in exactly one key; the "
        "verification note in `results/verification_ablation_arms.md` records the comparison.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    rows = [archive_one(*spec) for spec in REPORTED_RUNS]
    manifest = ARCHIVE / "MANIFEST.md"
    manifest.write_text(render(rows), encoding="utf-8")
    print(f"Archived {len(rows)} configurations to {ARCHIVE.relative_to(ROOT)}")
    print(f"Wrote {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
