# PG-JMADKFC for Incomplete Metabolomics Data

**Prototype-Guided Joint Missingness-Aware Deep Kernel Fuzzy Clustering** — Round 2 computational evidence, fixed configuration Z01. Repository release: **2026-12-27**.

This repository package accompanies the revised manuscript *Prototype-Guided Deep Kernel Fuzzy Clustering with Iterative Missing-Entry Refinement for Incomplete Metabolomics Data*. It includes the exact recovered training sources, prepared benchmark inputs, fixed baseline parameters, experiment plans, archived fit-level results and independent summary scripts. Historical source directories retain their original names because imports and source hashes depend on them. The proposed method in the revised manuscript is Z01; historical candidate methods are not additional external baselines.

## Verify the released tables (lightweight)

A lightweight verification path is available for readers who want to inspect the archived evidence without installing a neural-learning stack. It recomputes summary statistics, paired tests, rate-balanced comparisons and structural statistics; it uses the original archived per-mask iterative-SVD recovery rows.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verification.txt
python scripts/check_release.py
python scripts/verify_results.py --archived-svd --output verification_outputs
```

This path was checked for this release; all 16 regenerated numerical CSVs agreed with the archived CSVs within numerical tolerance. It does not replay SVD or retrain any neural model. See `results/release_audit_2026-12-27.json` for the verification scope. Use a new or empty output directory for each invocation.

## Full numerical verification and model replay

Python 3.13 on Linux x86_64 with AVX2 is recommended. The recorded numerical environment used Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, and one numerical-library thread per fit. Full historical environment details are in `FR1_implementation/environment_current.json` and `P10G4R5c_Factorial/environment_amd.json`. The requirements file pins the principal packages, not a portable bitwise-identical environment for all platforms.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/verify_results.py --output verification_outputs
```

The last command, without `--archived-svd`, recomputes the primary statistics, factorial and norm-budget contrasts, the cross-rate metrics, 100 fixed-rank iterative SVD recovery references, strength summaries and structural prototype statistics. It does not retrain neural models or perform hyperparameter selection. The released summary CSVs are under `results/`. Use a new output directory if you have already run lightweight verification.

### Replay a fixed fit

```bash
python scripts/replay_fit.py primary --method Z01 --output replay_outputs/z01.jsonl
python scripts/replay_fit.py primary --method FCM-Mean --output replay_outputs/fcm_mean.jsonl
```

The default replays the first matching archived job. Use `--limit N` or `--all` to extend the replay; omit `--method` to include every method in the specified panel. The output file must not exist. The original runners and archived raw results are never overwritten by this wrapper. Other panel arguments: `estimator`, `factorial`, `guard`, `robustness`, `strength`. The factorial panel replays the 300 new controls; its 100 full-model outcomes are from `primary`. The strength panel replays the 60 new fits for gamma 1 and 5; gamma 3 reuses 30 primary fits. The development estimator panel replays six controls; the 30 development Z01 results are preserved in `FR_targeted3/fits.jsonl`. Replay is sequential to keep its behavior simple; full neural replays can be computationally expensive.

The archived training code includes a historical new-seed audit that scans available JSONL files; subsequent diagnostics intentionally reuse primary seeds. Use the new replay wrapper rather than rerunning that historical orchestration entry point on this cumulative archive. Numerical equivalence depends on the actual environment. Two primary replay smoke tests are recorded in `results/replay_smoke_test.json`.

## Repository map

| Path | Contents |
|---|---|
| `FR1_implementation/` | Observed-only calibration pilots, full-observation refit and detached completion |
| `FR_targeted3/run_targeted.py` | Fixed Z01 parameter binding and reconstruction-relative norm budget |
| `P10G4R1_Reproducibility/frozen/` | Prepared datasets, baseline configuration definitions, baseline and shared algorithm implementations |
| `FR_Z01_evidence/` | Primary benchmark, development estimator controls, norm-budget comparison, plans and raw records |
| `FR_Z01_final_validation/` | Additional missingness scenarios, complete secondary factorial controls, structural interpretation |
| `FR_Z01_strength/` | Missingness-strength diagnostic |
| `manuscript_ready/` | Historical preparation evidence, 40-candidate summaries, development ledgers, draft figure sources and metadata |
| `results/` | Recomputed final numerical tables, test report and smoke replay summary |
| `scripts/` | Non-destructive replay and verification entry points |
| `archive_notes/`, `R4f/`, `P10G4R5*`, `FR1_*`, `FR_extension/`, `FR_targeted_report/` | Historical provenance and code dependencies; not additional final confirmation results |

The file `P10G4R1_Reproducibility/frozen/src/pg_jmadkfc.py` is a historical base implementation. The final Z01 fit is obtained through `FR_targeted3/run_targeted.py`, `FR1_implementation/fr_core.py` and the linked frozen classes. For the final method, use the replay entry point rather than a legacy `run_one.py` invocation.

## Evaluation scope and configuration selection

- Primary: five reused datasets, MAR/MNAR 20%, ten matched new seed blocks, 16 methods (Z01 and 15 fixed baselines), 1,600 fits. The baseline settings are preserved in `plan_confirm.json` and `frozen/locked_baselines.json`.
- Development: 40 proposed candidate configurations, 30 conditions per complete configuration; additional label-assisted selection was applied to the proposed method while the baseline configurations were retained from their earlier protocol. The configuration-selection histories and search budgets were not identical. Reference labels are excluded from model fitting and calibration; they were used in development assessment. No confirmation-stage retuning was performed. This is a matched-condition comparison of evaluated fixed configurations, not a comparison of equally optimized algorithms.
- Secondary factorial: 300 new controls plus 100 reused full-model primary outcomes. The two conditional ARI effects are significant after Holm adjustment; the interaction is not. This analysis was designed after the primary outcomes.
- Guard: 100 matched uncapped controls; stability benefits coexist with clustering and recovery trade-offs. No noninferiority claim.
- Robustness: 630 fits, including an internal uncapped control; five common external baselines. The 10–30% rate-balanced summary assigns equal weight to the rate-specific means (30, 100, 30 conditions per method). The six-method cross-rate comparison is descriptive; it is not inference against all 15 baselines.
- Strength: 60 new fits and 30 reused primary fits, 15 per mechanism–strength combination, fixed missingness rate 20%. The additional stress and strength studies are not independent biological-cohort validation.

## Primary evidence at a glance

| Quantity | Archived result |
|---|---:|
| Primary mean ARI | 0.101585 |
| Primary mean NMI | 0.082593 |
| Primary mean ACC | 0.655028 |
| ARI gain over MICE+DEC | +0.020543 (25.35%) |
| Positive ARI contrasts after Holm correction | 15/15 |
| Rate-balanced ARI (10%, 20%, 30%) | 0.098363 |
| Rate-balanced NMI | 0.081050 |
| Rate-balanced ACC | 0.649843 |

These values describe the evaluated fixed configurations, not independent-cohort generalization. See the full tables, uncertainty estimates, unfavorable comparisons and diagnostic trade-offs below.

## Evidence index

See [RESULTS_INDEX.md](RESULTS_INDEX.md) for the correspondence between manuscript Tables 6–16 and the verification outputs. Historical draft figure numbering under `manuscript_ready/figures/` is not the final manuscript numbering. The missingness-strength plot was regenerated from the final Table 15 data in `results/figures/` with final Figure 6 naming; it is not asserted to be a byte-identical copy of the manuscript artwork.

## Limitations and publication conditions

The numerical verification checks the supplied archive, not the identity of the original biological cohorts or the licensing of source data. Consult [DATA_PROVENANCE.md](DATA_PROVENANCE.md) before public redistribution. Modest absolute agreement, weaker MTBLS404 performance, severe structured missingness limitations and incomplete feature mapping remain material. No universal superiority or external biological validation is claimed. The original raw source files and some historical baseline-search outcomes are not supplied in this archive. Historical draft documents are not the final paper or an additional source of final claims. The December 27 release only updates documentation and verification utilities; all model sources, fixed configurations, fit archives and numerical results remain unchanged from the earlier Round 2 package. Private review correspondence and internal response drafts are excluded. No license for third-party data or code is inferred; the repository owner should retain existing applicable notices and confirm redistribution permissions.
