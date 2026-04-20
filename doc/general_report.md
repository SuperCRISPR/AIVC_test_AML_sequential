# AIVC_DIPG General Report

## Summary
- Established the project-level architecture for a disease-adaptive virtual-cell workflow.
- Locked AML as the public proof-of-concept disease for Phases 2 through 4.
- Selected scGPT as the default pretrained backbone for initial deployment and downstream adaptation.
- Deferred the drug-treatment single-cell branch until the perturb-seq plus patient-tissue pipeline is validated.
- Completed Phase 1 pretrained deployment using the named conda environment `AIVC_DIPG`.

## Key Design Decisions
- Use scRNA-seq as the sole mandatory data modality for the first implementation path.
- Standardize all future datasets to `AnnData` with a shared metadata contract.
- Separate the work into four execution phases:
  - pretrained model deployment
  - public dataset harmonization
  - perturb-seq fine-tuning
  - patient-tissue continual fine-tuning
- Use patient-level and perturbation-level splitting to prevent data leakage.

## Selected Foundation Model Direction
- Primary deployment target: scGPT.
- Backup reference models: Geneformer and scFoundation.
- Reason for default selection:
  - direct single-cell expression modeling support
  - explicit perturbation workflow support
  - practical local deployment path
- Phase 1 deployed version:
  - `scgpt 0.2.4`
  - `torch 2.2.0+cu121`
  - `scanpy 1.10.1`
  - `anndata 0.10.7`

## Selected Public Datasets
- Perturb-seq core dataset: `GSE200201`
- AML patient cohort: `GSE116256`
- AML external validation cohort: `GSE130756`

## Current Repository Status
- `doc/general_plan.md` defines the overall design and phase interfaces.
- `Phase_1` contains the first executable deployment phase.
- `Phase_1/artifacts/runtime/` contains runtime validation outputs.
- `Phase_1/artifacts/checkpoints/blood/` contains the active pretrained checkpoint files.
- `Phase_1/artifacts/smoke_test/` contains the completed embedding smoke-test outputs.

## Current Risks
- A fresh conda solve from the environment specification may still be slow on this machine, so the current deployment relies on cloning the existing local `scgpt_env`.
- The active checkpoint source was copied from a local cached pretrained model directory, not re-downloaded from Google Drive during this run.
- Public data harmonization may require additional metadata normalization in later phases.

## Readiness
- The repository is now structured to support Phase 1 execution and later per-phase planning.
- Phase 1 is complete and Phase 2 can start from a working scGPT deployment with validated GPU inference.
