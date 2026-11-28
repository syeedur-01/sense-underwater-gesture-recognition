# Subplan — remaining work, replacing `Final_plan.md` from P10.5 onward

**Status:** active. **Supersedes:** `Final_plan.md`, Phase 10 task P10.5 through the end of
the document (Phases 10–13, Notebooks, Publication Artifact Index, Appendices).
**Does not supersede:** `Final_plan.md` Phases 0–10 up to and including P10.4, which are
complete and remain the historical record.

**Owners.** `AG` = antigravity (documentation, notebooks, derived analysis artefacts).
`ME` = the primary coding agent (`src/`, `scripts/`, `tests/`, evaluation runs, commits,
verification).

---

## 1. Scope rules

1. The reported study poses three questions (RQ1 performance, RQ2 enhancement method,
   RQ3 cross-scenario), two hypotheses (H1 cross-scenario, H2 enhancement method) and two
   contributions (C1 integrated design, C3 cross-scenario bound). C2 is withdrawn.
2. The enhancement experiment is reported as a **preprocessing method selection between
   FUnIE-GAN and WaterNet**. The unenhanced arm is internal only.
3. The stereo and text-guidance experiments, and the paired-test consolidation, are
   retained in the internal record and are **outside the report** (decision D25).
4. No ablation artefact of any kind is produced: no ablation notebook, no ablation
   figure, no ablation table, no ablation section, no module-attribution claim.
5. D18 (±0.020 band), D21 (per-fold macro F1 with coverage) and D24 (title) stand.
6. No university-template assembly, no final report file, no latency or efficiency claim,
   no new statistics module.
7. `docs/thesis/` is local-only; nothing under it is staged or committed. No commits
   without explicit owner approval.

---

## 2. Phases

### S0 — Technical prerequisites (ME)

| ID | Task | Deliverable | Verification |
|---|---|---|---|
| S0.1 | Add the WaterNet vs FUnIE-GAN paired test to `scripts/run_ablation.py`, using the existing `paired_scenario_test` helper; write `results/experiment_3_enhancement/paired_tests_reported.csv` | CSV + code change | Accuracy mean +0.0111, t p = 0.0952; macro F1 mean +0.0263, Wilcoxon p = 0.0781; both non-significant |
| S0.2 | Verify the four ablation checkpoints against `metrics.json` provenance and the four confusion matrices against the reported accuracies | Verification note | All four hashes match; all four matrices sum to 2,465 |
| S0.3 | Commit `src/evaluation/ablation.py`, `scripts/run_ablation.py`, `tests/test_ablation.py`, the four result directories and `results/ablation_master_summary.md`, with a message stating the evaluation is recorded but outside the thesis scope | Commit | Tests pass; commit message states the scope decision |
| S0.4 | Copy the exact configs behind every reported number into `results/archived_configs/` | Directory | One config per reported run, matched to its checkpoint hash |

### S1 — Knowledge-base reconciliation (AG)

| ID | Task | Deliverable |
|---|---|---|
| S1.1 | Add **D25** to `project_facts/DECISION_LOG.md` | Decision record |
| S1.2 | Add **E14–E17** to `project_facts/EXPERIMENT_LOG.md`, each marked "outside report scope by D25" | Four records |
| S1.3 | Add an internal-record section to `project_facts/RESULTS.md`: seven-row table, per-scenario enhancement summary, per-class stereo summary, paired tests | Section |
| S1.4 | Register runs, result directories, hashes, tests and the exclusion note in `_internal/EVIDENCE_INDEX.md` | Entries |
| S1.5 | Rewrite `project_facts/LIMITATIONS.md` §2.5 with the approved wording; §7 rows become "no claim made" | Sections |
| S1.6 | Withdraw C2 and apply the three-question structure in `planning/CLAIM_EVIDENCE_MATRIX.md` and `project_facts/PROJECT_OVERVIEW.md` | Updates |
| S1.7 | Re-scope F25/T26 in `figures/FIGURE_INDEX.md` to the two-arm comparison; withdraw F26/F27 | Index |
| S1.8 | Update `planning/OPEN_QUESTIONS.md`, `WRITING_STATUS.md`, `THESIS_BLUEPRINT.md`, `LITERATURE_REVIEW_PLAN.md` | Updates |
| S1.9 | Add an anti-ablation consistency check to `_internal/CONSISTENCY_CHECK.md` | Check |

**Exit criterion S1:** no knowledge-base document states or implies that a module
contribution was measured, and every E14–E17 value is recorded with a path.

### S2 — Chapter 3 revision (AG)

| ID | Task |
|---|---|
| S2.1 | Rewrite §3.2.2 as preprocessing method selection between two enhancement models |
| S2.2 | Replace the "Ablation configurations" paragraph and four-row table with a two-row control configuration statement |
| S2.3 | Remove the unenhanced-arm reference from the augmentation subsection |
| S2.4 | Remove the sentence committing to stereo, text and enhancement ablation experiments |
| S2.5 | Delete the "Ablation study — complete" row from the project-plan table |
| S2.6 | Renumber and re-read for dangling cross-references |

**Exit criterion S2:** the chapter describes a control comparison and a two-method
preprocessing selection, and contains no ablation commitment.

### S3 — Enhancement method comparison artefacts (AG)

| ID | Task | Deliverable |
|---|---|---|
| S3.1 | Two-arm comparison table, deltas against FUnIE-GAN | `results/experiment_3_enhancement/comparison_table_reported.csv` |
| S3.2 | Enhancement section in `notebooks/07_final_evaluation.ipynb`: grouped bar chart plus per-scenario difference panel | Executed notebook |
| S3.3 | Export the figure at 300 dpi | `results/figures/` |
| S3.4 | Register F25 and T26 with caption and interpretation | `figures/FIGURE_INDEX.md` |

### S4 — Final comparison and headline figures (AG)

| ID | Task | Deliverable |
|---|---|---|
| S4.1 | Comparison table: baseline, control, proposed model, WaterNet variant, DARE, VT-UHGR; D18 and D21 rules applied | `results/final_comparison_table.md` |
| S4.2 | Comparison bar chart | `results/figures/` |
| S4.3 | Cross-scenario chart with error bars and coverage annotations | `results/figures/` |
| S4.4 | Baseline → control → proposed progression chart, unresolved segments marked | `results/figures/` |

### S5 — Limitations and results skeleton (AG)

| ID | Task | Deliverable |
|---|---|---|
| S5.1 | Honest limitations covering resolution, unresolved aggregates, the seven-image minimum-class caveat, single seed, unequal fold inventories, unverified physical conditions, no latency claim, and the individual-contribution wording | `results/limitations_and_honest_findings.md` |
| S5.2 | Results-section skeleton around RQ1–RQ3 and C1/C3 | `results/results_section_draft.md` |

### S6 — Publication inventory and tables (AG)

| ID | Task | Deliverable |
|---|---|---|
| S6.1 | Re-scoped artefact inventory; every path resolves | `results/publication_artifact_checklist.md` |
| S6.2 | Markdown export of every reported table | `results/thesis_ready_tables.md` |
| S6.3 | Update the `04` and `07` notebook entries in `planning/THESIS_BLUEPRINT.md` | Update |

### S7 — Notebook finalisation (AG)

| ID | Task | Deliverable |
|---|---|---|
| S7.1 | Finalise `notebooks/07_final_evaluation.ipynb`: confusion matrix, per-class report, cross-scenario section, enhancement comparison, final comparison table | Executed notebook |
| S7.2 | Confirm `notebooks/04_control_experiment_analysis.ipynb` remains control-only | Verification note |

### S8 — Reproducibility and handover (AG, verification ME)

| ID | Task | Deliverable |
|---|---|---|
| S8.1 | README final pass with reproduction instructions per reported configuration | `README.md` |
| S8.2 | Reproducibility checklist, every item linked to a file | `results/REPRODUCIBILITY_CHECKLIST.md` |
| S8.3 | Checkpoint manifest: reported checkpoints and eight fold checkpoints; ablation checkpoints in a separate internal section | `checkpoints/ARCHIVE_MANIFEST.md` |
| S8.4 | Lock dependency versions (ME) | `requirements-lock.txt` |
| S8.5 | Final tag, only after explicit owner approval (ME) | Git tag |

### S9 — Chapter drafting (AG)

Order: Chapter 4, Chapter 6, Chapter 1, Chapter 2, Chapter 5. Follow DIU v2.1 and
`WRITING_STATUS.md`; every number traces to an evidence ID; no ranking language for
aggregate metrics.

---

## 3. Explicitly excluded from this subplan

| Original task | Reason |
|---|---|
| P10.5 "Control and ablation notebook" | Ablation artefacts are out of scope by D25. The control sections of `04` are already complete; the enhancement comparison moves to `07`. |
| Ablation sections of any notebook | Same. |
| Ablation study comparison chart (P11.2c) | Replaced by the enhancement method comparison chart. |
| Ablation results table (P12.1) | Replaced by the enhancement method comparison table. |
| H2/H3/H4 verdict visualisation | H3/H4 removed; H2 answered as unresolved in text and one figure. |
| RQ1–RQ4 answer requirement (Phase 11 exit) | Reduced to RQ1–RQ3. |
| Ablation training curves in P12.1 | Only reported runs are charted. |
| Ablation checkpoints as thesis evidence (P13.3) | Listed in a separate internal manifest section. |
| University template assembly / final report file | Deferred by owner decision. |

---

## 4. Mapping from `Final_plan.md`

| `Final_plan.md` | `subplan.md` |
|---|---|
| P10.5 | S2, S3, S7.2 (ablation notebook dropped) |
| P10.6 | Complete (E12); recorded in S1.2/S1.3 |
| P11.1 | S4.1 |
| P11.2 | S4.2–S4.4, S3.3 |
| P11.3 | S5.1 |
| P11.4 | S7.1 |
| P12.1 | S6.1, S3.3, S4.2–S4.4 |
| P12.2 | S6.2 |
| P12.3 | S5.2 |
| P12.4 | S0.4 |
| P13.1 | S8.1 |
| P13.2 | S8.4 |
| P13.3 | S8.3 |
| P13.4 | S8.2 |
| P13.5 | S8.5 |
| Notebooks table | S6.3, S7 |
| Appendix D | S8.3 |

---

## 5. Progress log

| ID | Owner | Status | Date | Note |
|---|---|---|---|---|
| S0.1 | ME | pending | | |
| S0.2 | ME | pending | | |
| S0.3 | ME | pending | | |
| S0.4 | ME | pending | | |
| S1 | AG | pending | | |
| S2 | AG | pending | | |
| S3 | AG | pending | | |
| S4 | AG | pending | | |
| S5 | AG | pending | | |
| S6 | AG | pending | | |
| S7 | AG | pending | | |
| S8 | AG/ME | pending | | |
| S9 | AG | pending | | |
