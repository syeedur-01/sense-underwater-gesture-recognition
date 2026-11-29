"""scripts/make_reported_artefacts.py
==================================
Build the reported tables and figures from recorded evaluation artefacts.

Every number is read from a ``metrics.json``, ``per_scenario_comparison.csv`` or
``paired_tests_reported.csv`` that a completed evaluation produced. Nothing is typed in
as a constant, so a table cannot disagree with the evaluation that backs it.

Outputs (all under ``results/``; nothing is written to ``docs/``):

    results/experiment_3_enhancement/comparison_table_reported.csv    T26
    results/experiment_3_enhancement/t27_paired_tests.md              T27
    results/experiment_3_enhancement/f25_per_scenario_accuracy.png    F25
    results/experiment_1_standard/f28_three_arm_summary.png           F28
    results/experiment_2_cross_scenario/fold_summary.csv              F23 data
    results/experiment_2_cross_scenario/f23_fold_results.png          F23
    results/reported_artefacts.md                                     manifest

The figures are staged into the thesis by the documentation step; this script only
produces and verifies them.

Usage (from the project root, venv active):
    python scripts/make_reported_artefacts.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:  # pragma: no cover - Windows console fallback
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib

matplotlib.use("Agg")  # headless

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.cross_scenario import present_class_macro_f1  # noqa: E402

RESULTS = ROOT / "results"
EXP1 = RESULTS / "experiment_1_standard"
EXP2 = RESULTS / "experiment_2_cross_scenario"
EXP3 = RESULTS / "experiment_3_enhancement"

#: The two reported enhancement arms (decision D25: unenhanced arm is internal only).
ENHANCEMENT_ARMS: dict[str, Path] = {
    "FUnIE-GAN": EXP1,
    "WaterNet": EXP3 / "waternet",
}

#: The three reported recognition arms (decision D25).
THREE_ARMS: dict[str, Path] = {
    "Single-image baseline": EXP1 / "baseline",
    "Backbone-matched control": EXP1 / "control",
    "Full model": EXP1,
}

NUM_CLASSES = 17

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)

ARM_COLOURS = {
    "Single-image baseline": "#7f7f7f",
    "Backbone-matched control": "#1f77b4",
    "Full model": "#d62728",
}


def load_metrics(directory: Path) -> tuple[dict, dict]:
    """Return ``(metrics, provenance)`` from an evaluation directory."""
    bundle = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    return bundle["metrics"], bundle["provenance"]


def load_label(directory: Path) -> str:
    """Return the evaluation label recorded beside the metrics."""
    bundle = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    return str(bundle.get("label", ""))


def build_t26() -> pd.DataFrame:
    """Tabulate the two reported enhancement arms with FUnIE-GAN as reference."""
    rows = []
    values: dict[str, dict[str, float]] = {}
    for arm, directory in ENHANCEMENT_ARMS.items():
        metrics, provenance = load_metrics(directory)
        values[arm] = {
            "Overall accuracy": float(metrics["overall_accuracy"]),
            "Macro F1": float(metrics["macro_f1"]),
            "Minimum class accuracy": float(metrics["min_class_accuracy"]),
            "Parameters": float(provenance["parameters"]),
        }

    reference = "FUnIE-GAN"
    for metric in ("Overall accuracy", "Macro F1", "Minimum class accuracy"):
        row = {"Metric": metric, reference: values[reference][metric]}
        for arm in ENHANCEMENT_ARMS:
            if arm == reference:
                continue
            row[arm] = values[arm][metric]
            row[f"Delta ({arm} - {reference})"] = values[arm][metric] - values[reference][metric]
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(EXP3 / "comparison_table_reported.csv", index=False, float_format="%.6f")
    return frame


def build_t27() -> str:
    """Render the reported paired-test table from the recorded statistics."""
    stats_frame = pd.read_csv(EXP3 / "paired_tests_reported.csv")

    lines = [
        "# T27 - Paired statistical tests for the enhancement comparison",
        "",
        "WaterNet minus FUnIE-GAN across the eight standard-split scenario groups.",
        "A Shapiro-Wilk test selected the paired test per comparison: the t-test where",
        "normality was not rejected, the Wilcoxon signed-rank test otherwise.",
        "",
        "| Comparison | n | Mean difference | SD | Shapiro-Wilk p | Test | p | Significant | Higher | Tied | Lower |",
        "|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    for _, row in stats_frame.iterrows():
        lines.append(
            f"| {row['comparison']} | {int(row['n'])} | {row['mean_diff']:+.4f} | "
            f"{row['sd_diff']:.4f} | {row['shapiro_p']:.4f} | {row['selected_test']} | "
            f"{row['paired_t_p'] if row['selected_test'] == 'paired_t' else row['wilcoxon_p']:.4f} | "
            f"{'yes' if row['significant'] else 'no'} | {int(row['n_a_better'])} | "
            f"{int(row['n_tied'])} | {int(row['n_b_better'])} |"
        )

    lines += [
        "",
        "Source: `results/experiment_3_enhancement/paired_tests_reported.csv`.",
        "",
    ]
    text = "\n".join(lines)
    (EXP3 / "t27_paired_tests.md").write_text(text, encoding="utf-8")
    return text


def plot_f25() -> None:
    """Per-scenario accuracy difference between the two enhancement arms."""
    scen = pd.read_csv(EXP3 / "per_scenario_comparison.csv")
    scen = scen.assign(delta=scen["acc_waternet"] - scen["acc_funie_gan"])
    scen = scen.sort_values("delta")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colours = ["#d62728" if value < 0 else "#2ca02c" for value in scen["delta"]]
    positions = np.arange(len(scen))
    ax.barh(positions, scen["delta"], color=colours, height=0.65)
    ax.set_yticks(positions)
    ax.set_yticklabels(scen["scenario"])
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Accuracy difference (WaterNet - FUnIE-GAN)")
    ax.set_title("Per-scenario accuracy difference on the standard test partition")

    span = float(scen["delta"].abs().max())
    ax.set_xlim(-span * 1.35, span * 1.35)
    for position, value in zip(positions, scen["delta"], strict=True):
        ax.text(
            value + (span * 0.04 if value >= 0 else -span * 0.04),
            position,
            f"{value:+.4f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=6.5,
            color="0.25",
        )

    metrics_f, _ = load_metrics(ENHANCEMENT_ARMS["FUnIE-GAN"])
    metrics_w, _ = load_metrics(ENHANCEMENT_ARMS["WaterNet"])
    stats_frame = pd.read_csv(EXP3 / "paired_tests_reported.csv")
    acc_row = stats_frame[stats_frame["comparison"].str.startswith("Accuracy")].iloc[0]

    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.text(
        0.5,
        0.02,
        (
            f"Overall accuracy: FUnIE-GAN {metrics_f['overall_accuracy']:.4f}, "
            f"WaterNet {metrics_w['overall_accuracy']:.4f}. "
            f"Mean difference {acc_row['mean_diff']:+.4f} "
            f"(SD {acc_row['sd_diff']:.4f}), paired t p = {acc_row['paired_t_p']:.4f}."
        ),
        ha="center",
        fontsize=7,
        color="0.3",
    )
    fig.savefig(EXP3 / "f25_per_scenario_accuracy.png")
    plt.close(fig)


def plot_f28() -> None:
    """Three reported arms side by side.

    Grouped bars only. No stacking, because the three arms are not additive
    components and a stacked bar would assert a decomposition that was never
    measured (decision D25).
    """
    metric_keys = [
        ("Overall accuracy", "overall_accuracy"),
        ("Macro F1", "macro_f1"),
        ("Minimum class accuracy", "min_class_accuracy"),
    ]
    arms = list(THREE_ARMS)
    recorded = {arm: load_metrics(directory)[0] for arm, directory in THREE_ARMS.items()}

    x = np.arange(len(metric_keys))
    width = 0.8 / len(arms)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for index, arm in enumerate(arms):
        values = [float(recorded[arm][key]) for _, key in metric_keys]
        positions = x + (index - (len(arms) - 1) / 2) * width
        bars = ax.bar(positions, values, width=width, label=arm, color=ARM_COLOURS[arm])
        ax.bar_label(bars, fmt="%.4f", fontsize=6.5, padding=1)

    ax.set_xticks(x)
    ax.set_xticklabels([label for label, _ in metric_keys])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Reported arms on the standard test partition")
    ax.legend(
        frameon=False,
        fontsize=7.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(arms),
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.text(
        0.5,
        0.02,
        "Macro-F1 differences lie inside the 0.020 single-seed band; "
        "the residual is not attributed to individual components.",
        ha="center",
        fontsize=6.5,
        color="0.35",
    )
    fig.savefig(EXP1 / "f28_three_arm_summary.png")
    plt.close(fig)


def build_f23() -> pd.DataFrame:
    """Per-fold cross-scenario summary and figure."""
    rows = []
    for fold in range(1, 9):
        directory = EXP2 / f"fold_{fold}"
        metrics, provenance = load_metrics(directory)
        per_class = pd.DataFrame(metrics["per_class_metrics"]).T
        per_class = per_class.apply(pd.to_numeric, errors="coerce")
        present = per_class[per_class["support"] > 0]
        label = load_label(directory)
        scenario = label.split("held out:")[-1].strip().rstrip(")") if "held out:" in label else ""

        rows.append(
            {
                "fold": fold,
                "held_out_scenario": scenario,
                "n_test_pairs": int(provenance["n_samples"]),
                "classes_present": int(len(present)),
                "coverage": len(present) / NUM_CLASSES,
                "accuracy": float(metrics["overall_accuracy"]),
                "macro_f1_present": present_class_macro_f1(per_class),
                "macro_f1_17class": float(metrics["macro_f1"]),
                "min_class_accuracy": float(metrics["min_class_accuracy"]),
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(EXP2 / "fold_summary.csv", index=False, float_format="%.6f")

    mean_acc = float(frame["accuracy"].mean())
    sd_acc = float(frame["accuracy"].std(ddof=1))
    half_width = float(stats.t.ppf(0.975, len(frame) - 1) * sd_acc / np.sqrt(len(frame)))
    ci_low, ci_high = mean_acc - half_width, mean_acc + half_width

    fig, (ax_acc, ax_f1) = plt.subplots(1, 2, figsize=(8.6, 4.0), sharex=True)
    positions = np.arange(len(frame))
    labels = [f"{row.held_out_scenario}" for row in frame.itertuples()]

    ax_acc.bar(positions, frame["accuracy"], color="#4c72b0", width=0.7)
    ax_acc.axhline(mean_acc, color="black", linewidth=0.9, linestyle="--")
    ax_acc.axhspan(ci_low, ci_high, color="black", alpha=0.08, linewidth=0)
    ax_acc.set_title(
        f"Accuracy (mean {mean_acc:.4f}, 95% CI {ci_low:.4f}-{ci_high:.4f})", fontsize=8.5
    )
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.08)

    ax_f1.bar(positions, frame["macro_f1_present"], color="#dd8452", width=0.7)
    ax_f1.plot(
        positions,
        frame["macro_f1_17class"],
        linestyle="none",
        marker="_",
        markersize=14,
        color="black",
        label="17-class macro F1",
    )
    ax_f1.set_title("Macro F1 over present classes", fontsize=8.5)
    ax_f1.set_ylim(0.0, 1.08)
    ax_f1.legend(frameon=False, fontsize=7, loc="upper right")

    for position, row in zip(positions, frame.itertuples(), strict=True):
        ax_acc.text(
            position,
            row.accuracy + 0.02,
            f"{row.coverage:.2f}",
            ha="center",
            fontsize=6,
            color="0.3",
        )

    ax_acc.set_xticks(positions)
    for axis in (ax_acc, ax_f1):
        axis.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)

    fig.suptitle(
        "Leave-one-scenario-out results across eight folds (class coverage above bars)",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(EXP2 / "f23_fold_results.png")
    plt.close(fig)

    return frame


def write_manifest(t26: pd.DataFrame, f23: pd.DataFrame) -> None:
    """Write the manifest that ties each output to its source and self-checks."""
    mean_acc = float(f23["accuracy"].mean())
    mean_cov = float(f23["coverage"].mean())
    mean_f1 = float(f23["macro_f1_present"].mean())
    mean_min = float(f23["min_class_accuracy"].mean())
    total_n = int(f23["n_test_pairs"].sum())

    lines = [
        "# Reported artefacts: tables and figures",
        "",
        "Generated by `scripts/make_reported_artefacts.py` from recorded evaluation",
        "artefacts. Every value is read from a file; none is typed in.",
        "",
        "| Output | Thesis item | Source |",
        "|---|---|---|",
        "| `experiment_3_enhancement/comparison_table_reported.csv` | T26 | `experiment_1_standard/metrics.json`, `experiment_3_enhancement/waternet/metrics.json` |",
        "| `experiment_3_enhancement/t27_paired_tests.md` | T27 | `experiment_3_enhancement/paired_tests_reported.csv` |",
        "| `experiment_3_enhancement/f25_per_scenario_accuracy.png` | F25 | `experiment_3_enhancement/per_scenario_comparison.csv` |",
        "| `experiment_1_standard/f28_three_arm_summary.png` | F28 | three `metrics.json` files (baseline, control, full model) |",
        "| `experiment_2_cross_scenario/f23_fold_results.png` | F23 | eight `experiment_2_cross_scenario/fold_*/metrics.json` |",
        "| `experiment_2_cross_scenario/fold_summary.csv` | F23 data | same |",
        "",
        "## Self-checks",
        "",
        "| Check | Expected | Computed |",
        "|---|---:|---:|",
        f"| Cross-scenario test pairs | 16,429 | {total_n:,} |",
        f"| Mean fold accuracy | 0.6542 | {mean_acc:.4f} |",
        f"| Mean present-class macro F1 | 0.5060 | {mean_f1:.4f} |",
        f"| Mean class coverage | 0.7647 | {mean_cov:.4f} |",
        f"| Mean fold minimum-class accuracy | 0.1380 | {mean_min:.4f} |",
        f"| WaterNet - FUnIE-GAN accuracy | 0.0077 | {t26.loc[t26['Metric'] == 'Overall accuracy', 'Delta (WaterNet - FUnIE-GAN)'].iloc[0]:+.4f} |",
        f"| WaterNet - FUnIE-GAN macro F1 | 0.0083 | {t26.loc[t26['Metric'] == 'Macro F1', 'Delta (WaterNet - FUnIE-GAN)'].iloc[0]:+.4f} |",
        "",
        "Expected values are the recorded ones in `docs/thesis/project_facts/RESULTS.md`.",
        "A mismatch means an artefact changed since the record was written.",
        "",
        "## Notes",
        "",
        "- F25 shows accuracy only. The per-scenario macro-F1 difference is reported as a",
        "  paired statistic in T27, not as a figure, because the two quantities are not",
        "  interchangeable (pooled versus unweighted per-scenario mean).",
        "- F28 uses grouped bars, never stacked: the arms are not additive components.",
        "- The unenhanced arm appears in neither output (decision D25).",
        "- The recorded cross-scenario minimum-class figure of 0.1380 is the mean of the",
        "  eight per-fold values, not the smallest of them; five folds record 0.0000 for at",
        "  least one present class, so the per-fold column must not be read as a minimum.",
        "- In F23 the 17-class marker coincides with the bar top wherever coverage is 1.00,",
        "  because present-class and 17-class macro F1 are then the same quantity.",
        "",
    ]
    (RESULTS / "reported_artefacts.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t26 = build_t26()
    build_t27()
    plot_f25()
    plot_f28()
    f23 = build_f23()
    write_manifest(t26, f23)

    print("T26 (reported enhancement comparison)")
    print(t26.to_string(index=False))
    print()
    print("F23 per-fold summary")
    print(f23.to_string(index=False))
    print()
    for path in (
        EXP3 / "comparison_table_reported.csv",
        EXP3 / "t27_paired_tests.md",
        EXP3 / "f25_per_scenario_accuracy.png",
        EXP1 / "f28_three_arm_summary.png",
        EXP2 / "fold_summary.csv",
        EXP2 / "f23_fold_results.png",
        RESULTS / "reported_artefacts.md",
    ):
        print(f"Wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
