# Prepared benchmark matrices and provenance

The five `.npz` inputs are exact copies of the prepared matrices in the supplied Z01 evidence archive. They are not independently re-downloaded or reconstructed from original study files. Dataset dimensions and recorded hashes are checked by `scripts/verify_results.py`. See `manuscript_ready/dataset_metadata_audit.csv`, `manuscript_ready/feature_annotation_audit.csv`, `manuscript_ready/metadata_references.md`, and the two accompanying JSON provenance records in `P10G4R1_Reproducibility/frozen/data/`.

| Matrix | Profiles × features | Original resource / benchmark description |
|---|---:|---|
| MTBLS161 | 59 × 29 | [MetaboLights](https://www.ebi.ac.uk/metabolights/MTBLS161) |
| MTBLS404 | 184 × 120 | [MetaboLights](https://www.ebi.ac.uk/metabolights/MTBLS404) |
| Human Cachexia | 77 × 63 | [MetaboAnalyst example data](https://rest.xialab.ca/api/download/metaboanalyst/human_cachexia.csv) |
| Plasma NMR | 90 × 41 | [MetaboAnalyst ROC analysis examples](https://www.metaboanalyst.ca/MetaboAnalyst/upload/RocUploadView.xhtml) |
| ST000688 | 33 × 119 | [Metabolomics Workbench](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST000688), [DOI](https://doi.org/10.21228/M83S48) |

## Qualifications

- The MTBLS404 benchmark contains 184 profiles; the underlying publication describes 183 adults. Do not equate the benchmark row count with independent subjects.
- ST000688 sample identifiers and labels were matched in the supplied audit; the numerical matrix and upstream processing have not independently been matched to the original study.
- Plasma NMR group identities remain encoded; clinical meaning and upstream processing have not been independently verified.
- Feature aliases and upstream preprocessing remain incompletely traceable. The results concern structural characterization, not independently validated biomarkers.
- Original raw source files are not included. The historical preparation script is retained for provenance but may require original inputs and its spreadsheet-reading dependency. Replay uses the five prepared matrices directly.
- Public accessibility does not establish unrestricted redistribution rights. Before making this bundle public, the repository owner must verify the applicable data-sharing terms for each provider and remove or replace files with access instructions where redistribution is not permitted. These files are provided to the author for review; no new data license is granted by this packaging step.
