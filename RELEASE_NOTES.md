# Round 2 repository release — 2026-12-27

This package supersedes the earlier Round 2 repository archive as an author-side GitHub update package. Configuration Z01 and the 15 baseline settings, prepared input matrices, original training sources, and archived experiment outcomes remain unchanged. No new model training or hyperparameter selection was undertaken for this packaging update.

Changes:
- Added cross-platform release integrity checking and a lightweight archive-only verification mode.
- The verification wrapper now defaults to a separate output directory and refuses to overwrite existing output directories.
- Updated the README and results index with verification scope and rate-balanced ARI, NMI and ACC.
- Added a dated record of fresh archive verification. All 16 numerical CSVs regenerated from the archived fit records (using archived SVD recovery rows) matched the previous results within floating-point tolerance.
- Retained the earlier two fixed-fit replay smoke checks, clearly distinguished from the current archive-only verification.

Historical draft figures, development stages and manifests are retained for traceability and are not final manuscript numbering or standalone evidence of current performance. Use RESULTS_INDEX.md and SHA256SUMS_RELEASE.txt as the release-level references. Private reviewer correspondence is not included.

The prepared-matrix provenance and redistribution checks described in DATA_PROVENANCE.md remain outstanding where indicated. Before uploading data publicly, verify the original providers' redistribution permissions; if necessary, replace affected prepared files with authorized access instructions and regenerate the release manifest. No new third-party license is asserted.
