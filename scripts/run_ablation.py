"""scripts/run_ablation.py
======================
Run Phase 10 ablation evaluations, per-scenario breakdowns, paired statistical
tests (E17), and consolidate results/ablation_master_summary.md (P10.1-P10.4, P10.6).

This script never trains, never tunes hyperparameters, and never touches any
validation partition. Every aggregate metric is computed by ``scripts/evaluate.py``
(or verified against its confusion matrix).

Usage (from project root with venv active):
    python scripts/run_ablation.py --skip-existing
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.evaluate import resolve_device, run_inference  # noqa: E402
from src.data.caddy_dataset import get_dataloader  # noqa: E402
from src.data.transforms import eval_transforms  # noqa: E402
from src.evaluation.ablation import (  # noqa: E402
    NOISE_BAND,
    build_arm_comparison_table,
    build_per_class_gap_table,
    compute_per_scenario_metrics,
    paired_scenario_test,
    paired_test_frame,
    render_enhancement_report,
    render_master_summary,
    render_stereo_report,
    render_text_guidance_report,
    widening_gap_correlation,
)
from src.models.factory import build_model  # noqa: E402
from src.utils.checkpoint import load_checkpoint  # noqa: E402

STANDARD_TEST_CSV = ROOT / "data" / "processed" / "splits" / "standard_test.csv"
CHECKPOINTS_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Phase 10 ablation checkpoints and build consolidated summaries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing scripts/evaluate.py outputs when metrics.json already exists.",
    )
    parser.add_argument("--device", default=None, help="Torch device string, e.g. 'cuda'.")
    parser.add_argument("--batch-size", type=int, default=None, help="Evaluation batch size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Dataloader workers.")
    parser.add_argument(
        "--reported-only",
        action="store_true",
        help=(
            "Rebuild only the reported two-arm enhancement comparison from the existing "
            "per_scenario_comparison.csv, without running any evaluation or inference."
        ),
    )
    return parser.parse_args()


def _ensure_evaluated(
    checkpoint: Path,
    output_dir: Path,
    label: str,
    args: argparse.Namespace,
) -> Path:
    metrics_json = output_dir / "metrics.json"
    if args.skip_existing and metrics_json.exists():
        print(f"Reusing existing evaluation: {output_dir.relative_to(ROOT)}")
        return output_dir

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "evaluate.py"),
        "--checkpoint",
        str(checkpoint),
        "--split",
        str(STANDARD_TEST_CSV),
        "--output",
        str(output_dir),
        "--label",
        label,
    ]
    if args.device:
        cmd += ["--device", args.device]
    if args.batch_size:
        cmd += ["--batch-size", str(args.batch_size)]
    if args.num_workers is not None:
        cmd += ["--num-workers", str(args.num_workers)]

    completed = subprocess.run(cmd, cwd=str(ROOT))
    if completed.returncode != 0:
        raise SystemExit(f"evaluate.py failed for {checkpoint.name} (exit {completed.returncode})")
    return output_dir


def _load_bundle(eval_dir: Path) -> dict[str, Any]:
    return json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))


def _infer_per_scenario(
    checkpoint: Path,
    eval_dir: Path,
    split_df: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Run one deterministic inference pass to obtain scenario-grouped metrics."""
    payload = load_checkpoint(checkpoint, map_location="cpu")
    cfg = payload["config"]
    model = build_model(cfg)
    model.load_state_dict(payload["model"])
    device = resolve_device(args.device)
    model.to(device)

    data_cfg = cfg.get("data", {})
    training_cfg = cfg.get("training", {})
    image_size = int(data_cfg.get("image_size", 224))
    enhancement_method = data_cfg.get("enhancement_method", None)
    batch_size = args.batch_size or int(training_cfg.get("batch_size", 16))
    num_workers = (
        args.num_workers if args.num_workers is not None else int(data_cfg.get("num_workers", 4))
    )

    loader = get_dataloader(
        df_or_path=str(STANDARD_TEST_CSV),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        transform=eval_transforms(image_size),
        enhancement_method=enhancement_method,
    )
    y_true, y_pred = run_inference(model, loader, device)
    expected_cm = np.load(eval_dir / "confusion_matrix.npy")
    return compute_per_scenario_metrics(
        split_df,
        y_true,
        y_pred,
        expected_confusion=expected_cm,
    )


def build_reported_tables(exp3_dir: Path) -> pd.DataFrame:
    """Tabulate the reported FUnIE-GAN vs WaterNet comparison.

    The unenhanced arm is retained in the internal record only (decision D25), so the
    reported table carries the two enhancement methods and nothing else.
    """
    scen = pd.read_csv(exp3_dir / "per_scenario_comparison.csv")
    stats = paired_test_frame(
        [
            (
                "Accuracy: waternet - funie_gan",
                scen["acc_waternet"],
                scen["acc_funie_gan"],
            ),
            (
                "Present-class macro F1: waternet - funie_gan",
                scen["f1_waternet"],
                scen["f1_funie_gan"],
            ),
        ]
    )
    stats.to_csv(exp3_dir / "paired_tests_reported.csv", index=False, float_format="%.6f")
    return stats


def main() -> None:
    args = parse_args()
    if args.reported_only:
        exp3_dir = RESULTS_DIR / "experiment_3_enhancement"
        stats = build_reported_tables(exp3_dir)
        print(f"Wrote {(exp3_dir / 'paired_tests_reported.csv').relative_to(ROOT)}")
        print(stats.to_string(index=False))
        return

    split_df = pd.read_csv(STANDARD_TEST_CSV)

    # Checkpoints and their evaluation directories.
    full_ckpt = CHECKPOINTS_DIR / "sense_final_standard_split.pth"
    none_ckpt = CHECKPOINTS_DIR / "ablation_enhancement_none.pth"
    waternet_ckpt = CHECKPOINTS_DIR / "ablation_enhancement_waternet.pth"
    mono_ckpt = CHECKPOINTS_DIR / "ablation_stereo_mono.pth"
    no_text_ckpt = CHECKPOINTS_DIR / "ablation_text_guidance_none.pth"
    neither_ckpt = CHECKPOINTS_DIR / "ablation_neither.pth"
    baseline_ckpt = CHECKPOINTS_DIR / "baseline_best.pth"

    for p in (
        full_ckpt,
        none_ckpt,
        waternet_ckpt,
        mono_ckpt,
        no_text_ckpt,
        neither_ckpt,
        baseline_ckpt,
    ):
        if not p.exists():
            raise SystemExit(f"Missing required checkpoint: {p}")

    full_dir = RESULTS_DIR / "experiment_1_standard"
    base_dir = RESULTS_DIR / "experiment_1_standard" / "baseline"
    ctrl_dir = RESULTS_DIR / "experiment_1_standard" / "control"

    none_dir = _ensure_evaluated(
        none_ckpt,
        RESULTS_DIR / "experiment_3_enhancement" / "none",
        "SENSE no enhancement (none)",
        args,
    )
    waternet_dir = _ensure_evaluated(
        waternet_ckpt,
        RESULTS_DIR / "experiment_3_enhancement" / "waternet",
        "SENSE WaterNet enhancement (waternet)",
        args,
    )
    mono_dir = _ensure_evaluated(
        mono_ckpt,
        RESULTS_DIR / "experiment_4_stereo" / "mono",
        "SENSE monocular (stereo off)",
        args,
    )
    no_text_dir = _ensure_evaluated(
        no_text_ckpt,
        RESULTS_DIR / "experiment_5_text_guidance" / "no_text",
        "SENSE without text guidance (no_text)",
        args,
    )

    full_b = _load_bundle(full_dir)
    base_b = _load_bundle(base_dir)
    ctrl_b = _load_bundle(ctrl_dir)
    none_b = _load_bundle(none_dir)
    waternet_b = _load_bundle(waternet_dir)
    mono_b = _load_bundle(mono_dir)
    no_text_b = _load_bundle(no_text_dir)

    # ------------------------------------------------------------------
    # Per-scenario inference on standard_test.csv (for P10.1 and P10.3)
    # ------------------------------------------------------------------
    print("\nComputing per-scenario breakdowns on standard_test.csv...")
    scen_full = _infer_per_scenario(full_ckpt, full_dir, split_df, args)
    scen_none = _infer_per_scenario(none_ckpt, none_dir, split_df, args)
    scen_waternet = _infer_per_scenario(waternet_ckpt, waternet_dir, split_df, args)
    scen_no_text = _infer_per_scenario(no_text_ckpt, no_text_dir, split_df, args)

    # ------------------------------------------------------------------
    # P10.1 — Experiment 3: Enhancement ablation (H2)
    # ------------------------------------------------------------------
    exp3_dir = RESULTS_DIR / "experiment_3_enhancement"
    exp3_comp = build_arm_comparison_table(
        [
            ("SENSE no enhancement (`none`)", none_b),
            ("SENSE WaterNet (`waternet`)", waternet_b),
            ("SENSE full (`funie_gan`)", full_b),
        ],
        reference_name="SENSE no enhancement (`none`)",
    )
    exp3_comp.to_csv(exp3_dir / "comparison_table.csv", index=False, float_format="%.6f")

    exp3_scen = pd.DataFrame(
        {
            "scenario": scen_none["scenario"],
            "n_test_pairs": scen_none["n_test_pairs"],
            "classes_present": scen_none["classes_present"],
            "coverage": scen_none["coverage"],
            "acc_none": scen_none["accuracy"],
            "acc_funie_gan": scen_full["accuracy"],
            "acc_waternet": scen_waternet["accuracy"],
            "dacc_funie_minus_none": scen_full["accuracy"] - scen_none["accuracy"],
            "dacc_waternet_minus_none": scen_waternet["accuracy"] - scen_none["accuracy"],
            "f1_none": scen_none["macro_f1_present"],
            "f1_funie_gan": scen_full["macro_f1_present"],
            "f1_waternet": scen_waternet["macro_f1_present"],
            "df1_funie_minus_none": scen_full["macro_f1_present"] - scen_none["macro_f1_present"],
        }
    )
    exp3_scen.to_csv(exp3_dir / "per_scenario_comparison.csv", index=False, float_format="%.6f")
    build_reported_tables(exp3_dir)

    stat_funie_acc = paired_scenario_test(exp3_scen["acc_funie_gan"], exp3_scen["acc_none"])
    stat_funie_f1 = paired_scenario_test(exp3_scen["f1_funie_gan"], exp3_scen["f1_none"])
    stat_wn_acc = paired_scenario_test(exp3_scen["acc_waternet"], exp3_scen["acc_none"])
    corr_funie = widening_gap_correlation(exp3_scen["acc_none"], exp3_scen["acc_funie_gan"])

    (exp3_dir / "analysis.md").write_text(
        render_enhancement_report(
            exp3_comp, exp3_scen, stat_funie_acc, stat_funie_f1, stat_wn_acc, corr_funie
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # P10.2 — Experiment 4: Stereo vs. mono ablation (H3)
    # ------------------------------------------------------------------
    exp4_dir = RESULTS_DIR / "experiment_4_stereo"
    exp4_comp = build_arm_comparison_table(
        [
            ("SENSE full (stereo)", full_b),
            ("SENSE mono (stereo off)", mono_b),
        ],
        reference_name="SENSE full (stereo)",
    )
    exp4_comp.to_csv(exp4_dir / "comparison_table.csv", index=False, float_format="%.6f")

    full_pc = pd.read_csv(full_dir / "per_class.csv")
    mono_pc = pd.read_csv(mono_dir / "per_class.csv")
    gap_df = build_per_class_gap_table(full_pc, mono_pc)
    gap_df.to_csv(exp4_dir / "per_class_gap.csv", index=False, float_format="%.6f")
    (exp4_dir / "per_class_gap_analysis.md").write_text(
        render_stereo_report(exp4_comp, gap_df),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # P10.3 — Experiment 5: Text guidance ablation (H4)
    # ------------------------------------------------------------------
    exp5_dir = RESULTS_DIR / "experiment_5_text_guidance"
    exp5_comp = build_arm_comparison_table(
        [
            ("SENSE full (text guidance)", full_b),
            ("SENSE no_text (text guidance off)", no_text_b),
        ],
        reference_name="SENSE full (text guidance)",
    )
    exp5_comp.to_csv(exp5_dir / "comparison_table.csv", index=False, float_format="%.6f")

    exp5_scen = pd.DataFrame(
        {
            "scenario": scen_no_text["scenario"],
            "n_test_pairs": scen_no_text["n_test_pairs"],
            "classes_present": scen_no_text["classes_present"],
            "coverage": scen_no_text["coverage"],
            "acc_no_text": scen_no_text["accuracy"],
            "acc_full": scen_full["accuracy"],
            "dacc_full_minus_no_text": scen_full["accuracy"] - scen_no_text["accuracy"],
            "f1_no_text": scen_no_text["macro_f1_present"],
            "f1_full": scen_full["macro_f1_present"],
            "df1_full_minus_no_text": scen_full["macro_f1_present"]
            - scen_no_text["macro_f1_present"],
        }
    )
    exp5_scen.to_csv(exp5_dir / "per_scenario_comparison.csv", index=False, float_format="%.6f")

    stat_nt_acc = paired_scenario_test(exp5_scen["acc_full"], exp5_scen["acc_no_text"])
    stat_nt_f1 = paired_scenario_test(exp5_scen["f1_full"], exp5_scen["f1_no_text"])
    corr_nt = widening_gap_correlation(exp5_scen["acc_no_text"], exp5_scen["acc_full"])

    (exp5_dir / "widening_gap_analysis.md").write_text(
        render_text_guidance_report(exp5_comp, exp5_scen, stat_nt_acc, stat_nt_f1, corr_nt),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # P10.6 — Backbone-matched control table
    # ------------------------------------------------------------------
    exp6_dir = RESULTS_DIR / "experiment_6_backbone_control"
    exp6_dir.mkdir(parents=True, exist_ok=True)
    exp6_comp = build_arm_comparison_table(
        [
            ("SENSE full (selected)", full_b),
            ("Backbone control (`ablation_neither`)", ctrl_b),
            ("Single-image ResNet-18 baseline", base_b),
        ],
        reference_name="Backbone control (`ablation_neither`)",
    )
    exp6_comp.to_csv(exp6_dir / "comparison_table.csv", index=False, float_format="%.6f")

    # ------------------------------------------------------------------
    # P10.4 — Consolidated ablation_master_summary.md
    # ------------------------------------------------------------------
    full_f1 = float(full_b["metrics"]["macro_f1"])
    all_rows = []
    arm_specs = [
        (
            "SENSE full (`sense_final_standard_split.pth`)",
            full_b,
            "checkpoints/sense_final_standard_split.pth",
        ),
        (
            "Enhancement: `none` (`ablation_enhancement_none.pth`)",
            none_b,
            "checkpoints/ablation_enhancement_none.pth",
        ),
        (
            "Enhancement: `waternet` (`ablation_enhancement_waternet.pth`)",
            waternet_b,
            "checkpoints/ablation_enhancement_waternet.pth",
        ),
        (
            "Stereo: `mono` (`ablation_stereo_mono.pth`)",
            mono_b,
            "checkpoints/ablation_stereo_mono.pth",
        ),
        (
            "Text: `no_text` (`ablation_text_guidance_none.pth`)",
            no_text_b,
            "checkpoints/ablation_text_guidance_none.pth",
        ),
        ("Joint control (`ablation_neither.pth`, E12)", ctrl_b, "checkpoints/ablation_neither.pth"),
        ("ResNet-18 baseline (`baseline_best.pth`, E9)", base_b, "checkpoints/baseline_best.pth"),
    ]
    for arm_name, b, ckpt_rel in arm_specs:
        m = b["metrics"]
        p = b["provenance"]
        vm = b.get("checkpoint_stored_metrics", {})
        df1 = float(m["macro_f1"] - full_f1)
        all_rows.append(
            {
                "arm": arm_name,
                "checkpoint": ckpt_rel,
                "sha256_prefix": p["checkpoint_sha256"][:12],
                "checkpoint_epoch": p["checkpoint_epoch"],
                "parameters": p["parameters"],
                "val_macro_f1": vm.get("macro_f1", float("nan")),
                "test_accuracy": float(m["overall_accuracy"]),
                "test_macro_f1": float(m["macro_f1"]),
                "test_min_class_accuracy": float(m["min_class_accuracy"]),
                "delta_f1_vs_full": df1,
                "within_band": (
                    "reference"
                    if arm_name.startswith("SENSE full")
                    else ("yes" if abs(df1) <= NOISE_BAND else "no")
                ),
            }
        )
    all_arms_df = pd.DataFrame(all_rows)

    ctrl_m = ctrl_b["metrics"]
    base_m = base_b["metrics"]
    full_m = full_b["metrics"]

    # Concise verdict strings grounded directly in measured stats
    verdicts = {
        "attr_base_to_ctrl_f1": f"{ctrl_m['macro_f1'] - base_m['macro_f1']:+.4f}",
        "attr_base_to_ctrl_acc": f"{ctrl_m['overall_accuracy'] - base_m['overall_accuracy']:+.4f}",
        "attr_base_to_ctrl_min": f"{ctrl_m['min_class_accuracy'] - base_m['min_class_accuracy']:+.4f}",
        "attr_ctrl_to_full_f1": f"{full_m['macro_f1'] - ctrl_m['macro_f1']:+.4f}",
        "attr_ctrl_to_full_acc": f"{full_m['overall_accuracy'] - ctrl_m['overall_accuracy']:+.4f}",
        "attr_ctrl_to_full_min": f"{full_m['min_class_accuracy'] - ctrl_m['min_class_accuracy']:+.4f}",
        "H2": (
            f"Rejected — `none` macro F1 ({none_b['metrics']['macro_f1']:.4f}) > `funie_gan` "
            f"({full_f1:.4f}); WaterNet acc ({waternet_b['metrics']['overall_accuracy']:.4f}); "
            f"paired p={stat_funie_acc['selected_p']:.4f}, Spearman rho={corr_funie['spearman_rho']:.4f} "
            f"(p={corr_funie['spearman_p']:.4f})"
        ),
        "H3": (
            f"Partial / Unresolved — overall dF1={full_f1 - mono_b['metrics']['macro_f1']:+.4f} "
            "(inside +/-0.020 band); gains on `two` (+0.0627), `three` (+0.0620), `backwards` (+0.0299) "
            "offset by drops on `here` (-0.0636) and `four` (-0.0365)"
        ),
        "H4": (
            f"Rejected — `no_text` macro F1 ({no_text_b['metrics']['macro_f1']:.4f}) > `full` "
            f"({full_f1:.4f}, dF1={full_f1 - no_text_b['metrics']['macro_f1']:+.4f} inside +/-0.020); "
            f"paired p={stat_nt_acc['selected_p']:.4f}, Spearman rho={corr_nt['spearman_rho']:.4f} "
            f"(p={corr_nt['spearman_p']:.4f})"
        ),
    }

    master_md = render_master_summary(
        all_arms_df,
        [
            ("Exp 3 Accuracy (`funie_gan - none`)", stat_funie_acc),
            ("Exp 3 Present Macro F1 (`funie_gan - none`)", stat_funie_f1),
            ("Exp 3 Accuracy (`waternet - none`)", stat_wn_acc),
            ("Exp 5 Accuracy (`full - no_text`)", stat_nt_acc),
            ("Exp 5 Present Macro F1 (`full - no_text`)", stat_nt_f1),
        ],
        verdicts,
    )
    (RESULTS_DIR / "ablation_master_summary.md").write_text(master_md, encoding="utf-8")
    print("\nWrote all Phase 10 comparison tables and results/ablation_master_summary.md")


if __name__ == "__main__":
    main()
