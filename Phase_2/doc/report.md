# Phase 2 Report

## Summary
- Tasks completed:
  - Downloaded `GSE200201_RAW.tar`, `GSE116256_RAW.tar`, and `GSE130756_RAW.tar` and verified their expected byte sizes.
  - Extracted all supplementary archives and wrote archive member manifests.
  - Implemented parser support for the real supplementary layouts discovered after extraction.
  - Wrote a harmonized perturb-seq `AnnData` output for `GSE200201` from the `MOLM13_RNAseq_single_*` matrices.
  - Wrote metadata-level sample manifests for `GSE116256` and `GSE130756`.
  - Generated leakage-safe split manifests and validation summaries.
  - Generated QC and readiness figures for all three datasets.
- Milestones reached:
  - Phase 2 raw-data package is complete.
  - Phase 2 archive inspection is complete.
  - `GSE200201` has a processed `.h5ad` output at `Phase_2/artifacts/processed/GSE200201.h5ad`.
  - `GSE116256` and `GSE130756` have metadata-level readiness outputs and split manifests.

## Issues Encountered
- The first preprocessing pass failed because the supplementary archives did not use standard 10x `barcodes/features/matrix` naming.
- Resolved by updating the parser for `.cells.tsv.gz`, `.genes.tsv.gz`, `.matrix.mtx.gz`, `.protospacer_calls.csv.gz`, `.dem.txt.gz`, `.anno.txt.gz`, and `_dge.txt.gz`.
- `GSE200201` Matrix Market orientation was not uniform with the original assumption.
- Resolved by detecting matrix orientation from the matrix dimensions against the cell and gene file lengths.
- Scanpy import under the sandbox initially failed because Matplotlib and Numba attempted to create caches outside the writable workspace.
- Resolved by running Scanpy-dependent commands with `MPLCONFIGDIR` and `NUMBA_CACHE_DIR` redirected into `Phase_2/artifacts/`.
- `GSE116256` and `GSE130756` use dense gene-by-cell text matrices that are too large for a practical full matrix conversion within the current Phase 2 execution budget.
- Resolved by generating sample-level manifests, patient-level split manifests, and QC/readiness figures without fabricating converted matrices.
- `GSE200201` combo and SHARE-seq matrices are too large for the Phase 2 proof-of-concept package.
- Resolved by restricting the harmonized perturb-seq output to the 15 `MOLM13_RNAseq_single_*` samples and recording skipped groups in `GSE200201_skipped_triplet_groups.csv`.

## Pending Issues
- The current `GSE200201.h5ad` still reflects the large raw barcode universe for the 15 single-perturbation matrices, while the split manifests are derived from the protospacer call tables and therefore represent only the guide-assigned usable cells.
- If Phase 3 needs a compact perturbation training input, `GSE200201` should be regenerated with explicit filtering to protospacer-called cells before model fine-tuning.
- Full sparse conversion of `GSE116256` and `GSE130756` remains deferred.
- The current `GSE200201` summary reports `gene_overlap_ratio_scgpt = 0.0`; this should be rechecked before downstream vocabulary-based model-readiness interpretation.

## Notes for next phase
- Download verification:
  - `GSE200201`: `1325127680` bytes
  - `GSE116256`: `73246720` bytes
  - `GSE130756`: `295976960` bytes
- Processed/readiness summaries:
  - `GSE200201`: `15,683,654` rows in the current processed `.h5ad`, `36,717` genes, `978` perturbation groups represented in the protospacer metadata, `15` retained single-perturbation samples.
  - `GSE116256`: metadata-only summary with `41,090` cells across `43` samples and `24` patients.
  - `GSE130756`: metadata-only summary with `450,000` cells across `45` samples and `43` patients.
- Split summaries:
  - `GSE200201`: train `14,647`, validation `5,719`, test `17,272` guide-assigned cells from protospacer call tables.
  - `GSE116256`: train `30,820`, validation `6,000`, test `4,270` cells from metadata-level manifests.
  - `GSE130756`: `450,000` cells assigned to `external_validation`.
- Leakage validation:
  - `GSE200201`: leakage-free by `perturbation_gene`.
  - `GSE116256`: leakage-free by `patient_id`.
  - `GSE130756`: leakage-free by `patient_id`.
- Figure outputs:
  - `GSE200201`: `sample_cells.png`, `cells_per_sample_hist.png`, `split_composition.png`, `top_perturbations.png`, `scgpt_gene_overlap.png`
  - `GSE116256`: `sample_cells_top20.png`, `genes_per_sample_hist.png`, `split_composition.png`
  - `GSE130756`: `sample_cells_top20.png`, `genes_per_sample_hist.png`, `split_composition.png`
