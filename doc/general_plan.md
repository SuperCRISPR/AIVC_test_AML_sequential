# AIVC_DIPG General Plan

## 1. Project Summary
- Objective: build a reusable workflow for adapting a pretrained single-cell foundation model to disease-specific virtual-cell modeling, with DIPG as the target long-term application.
- Proof-of-concept disease: acute myeloid leukemia (AML).
- Backbone model default: scGPT with the `blood` checkpoint; fallback to `whole-human` if required.
- Phase 1 scope: inference-only deployment and smoke-test validation of the pretrained backbone.
- Drug-response single-cell branch: deferred until the perturb-seq plus patient-tissue workflow is validated.

## 2. Design Principles
- Use scRNA-seq as the only required omics input for pretraining adaptation, fine-tuning, and inference.
- Keep each project phase isolated in its own `Phase_X` directory.
- Standardize all later datasets to a shared `AnnData` contract to reduce downstream model- and task-specific branching.
- Avoid train/test leakage by splitting perturbation datasets by perturbation target and clinical datasets by patient identity.
- Treat pretrained model deployment, data harmonization, perturbation fine-tuning, and patient-tissue adaptation as separate milestones with explicit reports.

## 3. Shared Data Contract
- Canonical data container: `AnnData`.
- Required matrix:
  - `X`: cell-by-gene expression matrix after phase-specific preprocessing.
- Required `obs` fields:
  - `dataset_id`
  - `source_type`
  - `sample_id`
  - `patient_id`
  - `cell_line_id`
  - `condition`
  - `perturbation_gene`
  - `sgRNA`
  - `cell_label`
  - `split`
- Required `var` fields:
  - `gene_name`
  - `feature_id`
- Optional later-phase metadata:
  - `drug_name`
  - `dose`
  - `timepoint`
  - `batch_id`

## 4. Phase Architecture

### Phase 1: Pretrained Model Research, Deployment, and Smoke Test
- Compare scGPT, Geneformer, and scFoundation on:
  - scRNA-seq-only support
  - perturbation prediction support
  - local deployability
  - checkpoint availability
- Deploy scGPT locally in `AIVC_DIPG`.
- Validate runtime, package imports, checkpoint loading, and a minimal inference pass.

### Phase 2: Public Dataset Selection and Harmonization
- Lock proof-of-concept datasets:
  - Perturb-seq core: `GSE200201`
  - Multi-patient AML tissue cohort: `GSE116256`
  - External validation cohort: `GSE130756`
- Download and preprocess public data into harmonized `AnnData`.
- Define leakage-safe train, validation, and test partitions.

### Phase 3: Perturb-seq Fine-Tuning
- Adapt the pretrained backbone to perturbation-aware AML single-cell data.
- Incorporate perturbation metadata such as `sgRNA` and `perturbation_gene`.
- Compare frozen pretrained versus fine-tuned perturbation behavior on held-out perturbations.

### Phase 4: Multi-Patient Tissue Fine-Tuning
- Continue fine-tuning using patient-derived tissue scRNA-seq.
- Preserve perturbation sensitivity while improving cross-patient generalization.
- Evaluate integration quality, cell-state discrimination, and downstream perturbation ranking utility.

## 5. Leakage Control and Evaluation Strategy
- Perturb-seq split policy:
  - split by perturbation target or guide group, never by individual cell.
- Patient-tissue split policy:
  - split by patient ID, never by individual cell.
- External validation:
  - reserve `GSE130756` for downstream confirmation and robustness checks.
- Core metric families:
  - perturbation-response reconstruction metrics
  - differential-expression recovery metrics
  - latent integration and clustering quality metrics
  - patient-aware transfer performance metrics

## 6. Execution Milestones
1. Phase 1 completes with a working scGPT environment and a successful smoke-test artifact set.
2. Phase 2 completes with harmonized AML datasets and leakage-safe splits.
3. Phase 3 completes with a perturbation-aware fine-tuned model outperforming the frozen backbone on at least one primary perturbation metric family.
4. Phase 4 completes with improved patient-tissue adaptation while retaining most perturbation performance.

## 7. Risks and Controls
- Risk: CUDA may be unavailable in some execution contexts.
  - Control: Phase 1 must support CPU fallback and log GPU availability separately.
- Risk: public checkpoints or package dependencies may change.
  - Control: pin core dependencies in `environment.yml` and save artifact manifests.
- Risk: dataset label heterogeneity may complicate joint analysis.
  - Control: use a strict shared metadata schema and preprocessing report for each dataset.
- Risk: continual fine-tuning may erase perturbation knowledge.
  - Control: plan replay or mixed-batch training in Phase 4.

## 8. Acceptance Criteria
- `AIVC_DIPG` exists and can import the required Phase 1 packages.
- Phase 1 produces runtime and smoke-test artifacts under `Phase_1/artifacts/`.
- All later phases can consume a consistent `AnnData` schema without redefining core fields.
- General project structure is documented and ready for phase-by-phase execution.
