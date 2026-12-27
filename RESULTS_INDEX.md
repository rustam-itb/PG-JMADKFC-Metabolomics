# Manuscript evidence index

The current final manuscript's numbering is used below. Raw record files are immutable archive inputs. The CSVs in `results/` are recomputed derivatives; `Z01` is PG-JMADKFC. Where a CSV contains a broader set of metrics or methods than the printed table, the manuscript subset can be selected without recomputing fits.

| Manuscript | Verification CSV(s) | Raw evidence |
|---|---|---|
| Table 6 / Fig. 2 | `table06_primary.csv` | `FR_Z01_evidence/fits_confirm.jsonl` |
| Table 7 | `table07_dataset.csv` | primary fits |
| Table 8 | `table08_scenarios_all_methods.csv` | primary fits |
| Dataset exclusion | `dataset_exclusion.csv` | primary fits |
| Table 9 / Fig. 3 | `table09_factorial.csv`, `table09_factorial_inference.csv` | `FR_Z01_final_validation/fits_controls.jsonl` + Z01 primary fits |
| Table 10 | `table10_estimator_controls.csv` | `FR_Z01_evidence/fits_control.jsonl` + Z01 development fits |
| Table 11 / Fig. 4 | `table11_norm_budget.csv`, `table11_norm_budget_inference.csv` | `FR_Z01_evidence/fits_guard.jsonl` + Z01 primary fits |
| Table 12 | `table12_recovery.csv`, `svd_recovery_per_mask.csv` | primary recovery outputs + rank-five SVD recomputed on identical masks |
| Table 13 / Fig. 5(a,b) (including rate-balanced NMI and ACC) | `table13_cross_rate.csv`, `cross_rate_all_metrics.csv` | primary common-method fits + robustness MAR/MNAR 10%, 30% |
| Table 14 / Fig. 5(c) | `table14_additional_scenarios.csv` | `FR_Z01_final_validation/fits.jsonl` |
| Table 15 / Fig. 6 | `table15_strength.csv`, `figures/Fig6_Missingness_strength.*` | `FR_Z01_strength/fits.jsonl` + first three primary Z01 seed blocks |
| Table 16 | `table16_structural_interpretation.csv` | robustness Z01 decoded and observed contrast records |
| Table 5 / parameter selection | `manuscript_ready/all_40_tuning_configurations.csv`, `manuscript_ready/tuning_archive/` | development records, fixed configuration plans |

The `results/verification_report.json` file records archive-level checks. Two model replay smoke checks are reported separately; these do not constitute a full fresh rerun. Historical manifests describe the supplied original archive and may reference omitted review files or the old README; `SHA256SUMS_RELEASE.txt` is the authoritative manifest for this release package.

For the December 27 release, `results/release_audit_2026-12-27.json` records a fresh lightweight archive verification, including comparison of all 16 regenerated CSVs with the released numerical tables. See the root README for commands.
