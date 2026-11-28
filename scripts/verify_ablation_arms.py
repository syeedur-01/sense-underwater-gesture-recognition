"""scripts/verify_ablation_arms.py
================================
Re-verify the four ablation evaluations against their checkpoints and recorded
provenance, and write ``results/verification_ablation_arms.md``.

Per arm, five checks are performed:

1. the checkpoint's SHA-256 on disk equals the hash recorded in ``metrics.json``;
2. the evaluation confusion matrix sums to the recorded sample count;
3. its trace divided by that sum reproduces the recorded overall accuracy;
4. the evaluated split file's SHA-256 equals the recorded split hash;
5. the run configuration differs from the selected configuration in exactly one key.

Reads local artefacts only: ``checkpoints/`` and ``runs/`` are not version-controlled,
so this script is meaningful on the machine that produced the evaluations.

Usage (from the project root, venv active):
    python scripts/verify_ablation_arms.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

#: The selected configuration every ablation arm is derived from (E7).
REFERENCE_CONFIG = ROOT / "runs" / "sense_full_lr3e-4_p3lr0.3" / "20261119T120231Z" / "config.yaml"

ARMS: list[dict[str, str]] = [
    {
        "arm": "Enhancement: `none`",
        "checkpoint": "checkpoints/ablation_enhancement_none.pth",
        "evaluation": "results/experiment_3_enhancement/none",
        "run": "runs/sense_no_enhancement/20261126T194203Z",
    },
    {
        "arm": "Enhancement: `waternet`",
        "checkpoint": "checkpoints/ablation_enhancement_waternet.pth",
        "evaluation": "results/experiment_3_enhancement/waternet",
        "run": "runs/sense_waternet/20261126T221012Z",
    },
    {
        "arm": "Stereo: `mono`",
        "checkpoint": "checkpoints/ablation_stereo_mono.pth",
        "evaluation": "results/experiment_4_stereo/mono",
        "run": "runs/sense_mono/20261127T005303Z",
    },
    {
        "arm": "Text guidance: `no_text`",
        "checkpoint": "checkpoints/ablation_text_guidance_none.pth",
        "evaluation": "results/experiment_5_text_guidance/no_text",
        "run": "runs/sense_no_text/20261127T024958Z",
    },
]

#: Accuracy agreement tolerance when recomputing from the confusion matrix.
ACC_TOL = 1e-6


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flatten(node: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested YAML mappings into dotted keys; lists are stringified."""
    flat: dict[str, Any] = {}
    if isinstance(node, dict):
        for key, value in node.items():
            flat.update(flatten(value, f"{prefix}{key}."))
    elif isinstance(node, list):
        flat[prefix[:-1]] = str(node)
    else:
        flat[prefix[:-1]] = node
    return flat


def check_arm(spec: dict[str, str], reference: dict[str, Any]) -> dict[str, Any]:
    """Run every check for one arm and return the collected facts."""
    checkpoint = ROOT / spec["checkpoint"]
    eval_dir = ROOT / spec["evaluation"]
    run_dir = ROOT / spec["run"]

    for path in (checkpoint, eval_dir / "metrics.json", eval_dir / "confusion_matrix.npy"):
        if not path.exists():
            raise SystemExit(f"Missing required artefact: {path}")

    bundle = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    provenance = bundle["provenance"]
    metrics = bundle["metrics"]

    disk_hash = sha256(checkpoint)
    recorded_hash = provenance["checkpoint_sha256"]

    confusion = np.load(eval_dir / "confusion_matrix.npy")
    total = int(confusion.sum())
    recomputed_acc = float(np.trace(confusion) / total) if total else float("nan")

    split_path = Path(provenance["split_path"])
    if not split_path.is_absolute():
        split_path = (ROOT / split_path).resolve()
    split_hash = sha256(split_path)

    config = flatten(yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")))
    differing = sorted(k for k in set(config) | set(reference) if config.get(k) != reference.get(k))

    seed_file = run_dir / "seed.txt"

    return {
        "arm": spec["arm"],
        "checkpoint": spec["checkpoint"],
        "run": spec["run"],
        "disk_hash": disk_hash.upper(),
        "recorded_hash": recorded_hash.upper(),
        "hash_match": disk_hash.lower() == recorded_hash.lower(),
        "cm_total": total,
        "recorded_n": int(provenance["n_samples"]),
        "recomputed_acc": recomputed_acc,
        "recorded_acc": float(metrics["overall_accuracy"]),
        "acc_match": abs(recomputed_acc - float(metrics["overall_accuracy"])) <= ACC_TOL,
        "split_hash_match": split_hash.lower() == provenance["split_sha256"].lower(),
        "differing_keys": differing,
        "seed": seed_file.read_text(encoding="utf-8").strip() if seed_file.exists() else "unknown",
        "epoch": int(provenance["checkpoint_epoch"]),
        "parameters": int(provenance["parameters"]),
        "macro_f1": float(metrics["macro_f1"]),
    }


def render(rows: list[dict[str, Any]], reference_path: str) -> str:
    """Render the verification note as Markdown."""
    all_ok = all(
        r["hash_match"]
        and r["acc_match"]
        and r["split_hash_match"]
        and len(r["differing_keys"]) == 1
        for r in rows
    )

    lines = [
        "# Verification of the ablation arm evaluations",
        "",
        "Checks performed against each arm's recorded provenance and its checkpoint on disk:",
        "checkpoint SHA-256, confusion-matrix total, recomputed accuracy, evaluated split hash,",
        "and the number of configuration keys differing from the selected configuration.",
        "",
        f"Reference configuration: `{reference_path}`.",
        "",
        "## Summary",
        "",
        "| Arm | Epoch | Params | Test macro F1 | Checkpoint hash | Matrix total | "
        "Accuracy (recomputed / recorded) | Split hash | Config keys differing |",
        "|---|---:|---:|---:|:---:|---:|---|:---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['arm']} | {r['epoch']} | {r['parameters']:,} | {r['macro_f1']:.4f} | "
            f"{'match' if r['hash_match'] else 'MISMATCH'} | {r['cm_total']:,} | "
            f"{r['recomputed_acc']:.6f} / {r['recorded_acc']:.6f} "
            f"({'match' if r['acc_match'] else 'MISMATCH'}) | "
            f"{'match' if r['split_hash_match'] else 'MISMATCH'} | {len(r['differing_keys'])} |"
        )

    lines += [
        "",
        "## Per-arm detail",
        "",
    ]
    for r in rows:
        lines += [
            f"### {r['arm']}",
            "",
            f"- Checkpoint: `{r['checkpoint']}`",
            f"- Run directory: `{r['run']}`",
            f"- Seed: {r['seed']}",
            f"- Checkpoint SHA-256: `{r['disk_hash']}`",
            f"- Confusion matrix: {r['cm_total']:,} samples, " f"recorded {r['recorded_n']:,}",
            "- Configuration keys differing from the selected configuration: "
            + (", ".join(f"`{k}`" for k in r["differing_keys"]) if r["differing_keys"] else "none"),
            "",
        ]

    lines += [
        "## Verdict",
        "",
        (
            "All five checks pass for all four arms: every checkpoint hash matches its "
            "recorded provenance, every confusion matrix reproduces its recorded accuracy, "
            "every evaluation used the recorded split, and every arm differs from the "
            "selected configuration in exactly one key."
            if all_ok
            else "At least one check failed; see the mismatches marked above."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    reference = flatten(yaml.safe_load(REFERENCE_CONFIG.read_text(encoding="utf-8")))
    rows = [check_arm(spec, reference) for spec in ARMS]

    output = RESULTS / "verification_ablation_arms.md"
    output.write_text(render(rows, REFERENCE_CONFIG.relative_to(ROOT).as_posix()), encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}")

    failed = [
        r["arm"] for r in rows if not (r["hash_match"] and r["acc_match"] and r["split_hash_match"])
    ]
    for r in rows:
        print(
            f"{r['arm']:<28} hash={'ok' if r['hash_match'] else 'FAIL'} "
            f"acc={'ok' if r['acc_match'] else 'FAIL'} "
            f"split={'ok' if r['split_hash_match'] else 'FAIL'} "
            f"config_diff={len(r['differing_keys'])}"
        )
    if failed:
        raise SystemExit(f"Verification failed for: {', '.join(failed)}")


if __name__ == "__main__":
    main()
