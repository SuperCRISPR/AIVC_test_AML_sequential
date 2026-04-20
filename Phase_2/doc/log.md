# Phase 2 Log

[Edited on time: 2026-04-15 18:10:00]
Problem solved: Bootstrapped the Phase 2 planning, logging, reporting, source, and artifact directories for dataset acquisition and harmonization.
Edited files:
    [Phase_2/doc/plan.md: ADD 135 lines; DELETE 0 lines]
    [Phase_2/doc/log.md: ADD 8 lines; DELETE 0 lines]
    [Phase_2/doc/report.md: ADD 18 lines; DELETE 0 lines]
    [Phase_2/src/phase2_common.py: ADD 218 lines; DELETE 0 lines]
    [Phase_2/src/download_datasets.py: ADD 156 lines; DELETE 0 lines]
    [Phase_2/src/inspect_archives.py: ADD 121 lines; DELETE 0 lines]
    [Phase_2/src/preprocess_datasets.py: ADD 442 lines; DELETE 0 lines]
    [Phase_2/src/make_splits.py: ADD 175 lines; DELETE 0 lines]
    [Phase_2/src/visualize_qc.py: ADD 214 lines; DELETE 0 lines]
    [Phase_2/src/run_phase2.py: ADD 117 lines; DELETE 0 lines]

[Tested&Ran on time: 2026-04-15 18:19:17]
Running Result: Starting Phase 2 end-to-end pipeline.

[Tested&Ran on time: 2026-04-15 18:19:18]
Running Result: Downloading archive for GSE200201 from https://ftp.ncbi.nlm.nih.gov/geo/series/GSE200nnn/GSE200201/suppl/GSE200201_RAW.tar.

[Tested&Ran on time: 2026-04-15 18:52:06]
Running Result: Downloading archive for GSE116256 from https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116256/suppl/GSE116256_RAW.tar.

[Tested&Ran on time: 2026-04-15 18:53:58]
Running Result: Downloading archive for GSE130756 from https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130756/suppl/GSE130756_RAW.tar.

[Tested&Ran on time: 2026-04-15 19:04:35]
Running Result: Completed Phase 2 archive download pass and wrote download manifests.

[Tested&Ran on time: 2026-04-15 19:04:39]
Running Result: Inspected all Phase 2 archives with extract=True.

[Tested&Ran on time: 2026-04-15 19:04:39]
Running Result: GSE200201: no parseable matrices found; wrote metadata-only summary.

[Tested&Ran on time: 2026-04-15 19:04:39]
Running Result: GSE116256: no parseable matrices found; wrote metadata-only summary.

[Tested&Ran on time: 2026-04-15 19:04:39]
Running Result: GSE130756: no parseable matrices found; wrote metadata-only summary.

[Tested&Ran on time: 2026-04-15 19:04:39]
Running Result: Completed Phase 2 end-to-end pipeline.

[Tested&Ran on time: 2026-04-15 22:40:04]
Running Result: GSE200201: skipped 4 non-single perturbation matrices during Phase 2 harmonization.

[Tested&Ran on time: 2026-04-15 22:45:05]
Running Result: GSE200201: wrote harmonized AnnData to /media/sshuser/ExtData1/data/AIVC_DIPG/Phase_2/artifacts/processed/GSE200201.h5ad.

[Tested&Ran on time: 2026-04-15 22:45:31]
Running Result: GSE116256: generated metadata-only dense-matrix summary because full conversion is deferred for the current supplementary layout.

[Tested&Ran on time: 2026-04-15 22:48:33]
Running Result: GSE130756: generated metadata-only dense-matrix summary because full conversion is deferred for the current supplementary layout.

[Tested&Ran on time: 2026-04-15 22:52:18]
Running Result: GSE200201: generated split manifests using group column `perturbation_gene`.

[Tested&Ran on time: 2026-04-15 22:52:18]
Running Result: GSE116256: generated metadata-level split manifests using group column `patient_id`.

[Tested&Ran on time: 2026-04-15 22:52:18]
Running Result: GSE130756: generated metadata-level split manifests using group column `patient_id`.

[Tested&Ran on time: 2026-04-15 22:54:48]
Running Result: GSE200201: generated perturbation-level split manifests from protospacer call tables.

[Tested&Ran on time: 2026-04-15 22:54:48]
Running Result: GSE116256: generated metadata-level split manifests using group column `patient_id`.

[Tested&Ran on time: 2026-04-15 22:54:48]
Running Result: GSE130756: generated metadata-level split manifests using group column `patient_id`.

[Tested&Ran on time: 2026-04-15 22:54:49]
Running Result: GSE200201: generated metadata-driven perturb-seq readiness figures in /media/sshuser/ExtData1/data/AIVC_DIPG/Phase_2/artifacts/figures/GSE200201.

[Tested&Ran on time: 2026-04-15 22:54:49]
Running Result: GSE116256: generated metadata-only readiness figures in /media/sshuser/ExtData1/data/AIVC_DIPG/Phase_2/artifacts/figures/GSE116256.

[Tested&Ran on time: 2026-04-15 22:54:50]
Running Result: GSE130756: generated metadata-only readiness figures in /media/sshuser/ExtData1/data/AIVC_DIPG/Phase_2/artifacts/figures/GSE130756.

[Tested&Ran on time: 2026-04-15 22:56:14]
Running Result: GSE200201: generated perturbation-level split manifests from protospacer call tables.

[Tested&Ran on time: 2026-04-15 22:56:14]
Running Result: GSE116256: generated metadata-level split manifests using group column `patient_id`.

[Tested&Ran on time: 2026-04-15 22:56:14]
Running Result: GSE130756: generated metadata-level split manifests using group column `patient_id`.

[Edited on time: 2026-04-15 23:00:00]
Problem solved: Finalized the Phase 2 report with actual archive verification, preprocessing outcomes, split validation, figure outputs, and remaining blockers for Phase 3 readiness.
Edited files:
    [Phase_2/doc/log.md: ADD 6 lines; DELETE 0 lines]
    [Phase_2/doc/report.md: ADD 43 lines; DELETE 13 lines]

[Tested&Ran on time: 2026-04-15 22:58:52]
Running Result: GSE200201: skipped 4 non-single perturbation matrices during Phase 2 harmonization.

[Tested&Ran on time: 2026-04-15 23:02:03]
Running Result: GSE200201: wrote harmonized AnnData to /media/sshuser/ExtData1/data/AIVC_DIPG/Phase_2/artifacts/processed/GSE200201.h5ad.

[Tested&Ran on time: 2026-04-15 23:02:29]
Running Result: GSE116256: generated metadata-only dense-matrix summary because full conversion is deferred for the current supplementary layout.

[Tested&Ran on time: 2026-04-15 23:05:27]
Running Result: GSE130756: generated metadata-only dense-matrix summary because full conversion is deferred for the current supplementary layout.
