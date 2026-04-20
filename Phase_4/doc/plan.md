# Phase 4 Plan

## 1. Research Report

### 1.1 Primary Objective
- Goal:
  - continue adaptation of the Phase 3 perturbation-aware scGPT model using multi-patient AML tissue scRNA-seq so the model can better represent patient-derived disease heterogeneity while retaining perturbation sensitivity.
- Phase 4 output:
  - a patient-tissue fine-tuning framework built on the Phase 3 checkpoint path
  - harmonized patient-tissue `AnnData` inputs derived from `GSE116256`
  - optional external validation inputs derived from `GSE130756`
  - a retention-aware evaluation protocol covering both tissue adaptation and perturbation-knowledge preservation

### 1.2 Current Starting Point from Earlier Phases
- Phase 1 status:
  - scGPT was deployed locally in `AIVC_DIPG`.
  - The active pretrained checkpoint is available under `Phase_1/artifacts/checkpoints/blood`.
- Phase 2 status:
  - `GSE200201` was processed into a perturb-seq-ready package for later phases.
  - `GSE116256` and `GSE130756` were downloaded, extracted, and summarized, but remain metadata-only because their dense gene-by-cell text layouts were not fully converted.
  - Current tissue-cohort summaries:
    - `GSE116256`: `41,090` cells, `43` samples, `24` patients, metadata-only dense DGE status.
    - `GSE130756`: `450,000` cells, `45` samples, `43` patients, metadata-only dense DGE status.
- Phase 3 status:
  - A compact perturbation dataset was built from `GSE200201`.
  - A scGPT perturbation fine-tuning scaffold was implemented and executed manually by the human user.
  - Evaluation artifacts show the fine-tuned model strongly outperforms the frozen pretrained baseline under the current reconstruction-style perturbation evaluation.
  - The current evaluation is useful as an engineering validation, but still requires stricter generalization checks before strong biological claims.

### 1.3 Phase 4 Research Direction
- Continual or sequential fine-tuning is the most direct path:
  - initialize from the best Phase 3 model
  - expose the model to patient-derived tissue data
  - evaluate whether the adapted model improves patient-aware representation without catastrophically forgetting perturbation knowledge
- Data modality remains scRNA-seq only:
  - this stays aligned with the project blueprint and the current scGPT workflow
- Required tissue-specific capabilities:
  - patient-aware train/validation/test splitting
  - basic tumor-versus-normal or malignant-versus-nonmalignant annotation support
  - batch and sample harmonization
  - representation-level and label-level evaluation

### 1.4 Phase 4 Research Conclusions
- Phase 4 should keep scGPT as the only required backbone.
- Phase 4 should use the Phase 3 fine-tuned checkpoint as the default initialization target.
- The Phase 4 implementation must not assume that tissue cohorts are already training-ready; full matrix conversion of `GSE116256` is a first-class Phase 4 task.
- `GSE130756` should stay external by default and should not be mixed into the training split.
- Evaluation must explicitly check both:
  - patient-tissue adaptation quality
  - perturbation-knowledge retention relative to the Phase 3 checkpoint

## 2. Technical Plan

### 2.1 System Architecture
- Tissue data preparation layer
  - parse dense gene-by-cell matrices from `GSE116256`
  - normalize sample- and patient-level metadata
  - build harmonized patient-tissue `AnnData`
  - prepare optional external validation `AnnData` from `GSE130756`
- Tissue annotation and QC layer
  - identify basic cell compartments using metadata and expression signatures where available
  - distinguish malignant-like versus normal-like populations when possible
  - compute per-patient and per-sample QC summaries
- Model adaptation layer
  - initialize from the best Phase 3 checkpoint
  - fine-tune on patient-derived tissue cells
  - optionally mix replay batches from the Phase 3 perturbation dataset to reduce forgetting
- Evaluation layer
  - representation quality on patient tissue
  - patient-aware held-out performance
  - retention on Phase 3 perturbation evaluation
  - external validation on `GSE130756` when feasible
- Reporting layer
  - write structured metrics, visualization paths, and decision notes to `Phase_4/doc/report.md`

### 2.2 Data Design
- Primary training tissue cohort:
  - `GSE116256`
- External validation cohort:
  - `GSE130756`
- Perturbation retention cohort:
  - `Phase_3/artifacts/data/GSE200201_called_cells.h5ad`
- Required Phase 4 tissue schema:
  - `obs`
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
    - `malignancy_label`
    - `batch_id`
  - `var`
    - `gene_name`
    - `feature_id`
    - `id_in_vocab`
- Tissue-specific field defaults:
  - `source_type = patient_tissue`
  - `cell_line_id = NA`
  - `condition = untreated` unless explicit longitudinal or treatment status is known
  - `perturbation_gene = none`
  - `sgRNA = none`
- Split policy:
  - `GSE116256` must split by `patient_id`, never by cell
  - `GSE130756` remains `external_validation` by default

### 2.3 Module Breakdown
- `Phase_4/src/configs/phase4_scgpt_tissue.json`
  - external config file with `common`, `test_mode`, and `real_mode`
- `Phase_4/src/prepare_phase4_tissue_data.py`
  - dense-matrix conversion, metadata harmonization, patient-aware split assignment, and vocabulary mapping
- `Phase_4/src/annotate_phase4_tissue.py`
  - cell-state, lineage, and malignancy-label preparation using rule-based or marker-based logic
- `Phase_4/src/train_scgpt_tissue.py`
  - Phase 4 tissue fine-tuning entrypoint initialized from Phase 3
- `Phase_4/src/evaluate_scgpt_tissue.py`
  - patient-tissue adaptation and retention evaluation
- `Phase_4/src/plot_phase4_results.py`
  - visualization of patient-aware metrics, embeddings, retention summaries, and external-validation results
- `Phase_4/src/run_phase4_smoke.py`
  - non-long-running smoke validation for data/model/config wiring only

### 2.4 Training Design
- Initialization:
  - default initialization source is the best Phase 3 checkpoint
  `./Phase_3/artifacts/output/20260416_204941/model/best_model.pt`
  - fallback option is the frozen Phase 1 pretrained checkpoint for ablation only
- Recommended adaptation strategies:
  - primary strategy:
    - sequential fine-tuning from Phase 3 to tissue data
  - retention-aware strategy:
    - mixed fine-tuning with a small replay fraction of Phase 3 perturbation cells
  - ablation strategy:
    - tissue-only adaptation without replay to quantify forgetting
- Loss and optimization direction:
  - keep the scGPT-compatible expression modeling objective
  - add evaluation-time retention checks rather than prematurely changing the model structure in the first Phase 4 implementation
- Output directory policy:
  - shared output root with timestamped run subdirectories
  - save `best_model.pt`, `last_model.pt`, periodic checkpoints, config snapshots, metrics, and figures

### 2.5 Evaluation Design
- Tissue adaptation metrics:
  - held-out patient reconstruction metrics
  - patient-aware embedding separation or mixing quality
  - malignant-versus-normal discrimination quality when labels can be assigned
  - sample and patient batch-effect diagnostics
- Retention metrics:
  - rerun the Phase 3 perturbation evaluation on the Phase 4 checkpoint
  - compare against:
    - frozen Phase 1 model
    - best Phase 3 model
    - Phase 4 tissue-adapted model
- External validation metrics:
  - run the tissue-adapted model on `GSE130756`
  - report patient-aware and population-aware transfer behavior without retraining on that cohort
- Success criteria:
  - tissue adaptation improves at least one primary patient-aware metric relative to the Phase 3 checkpoint
  - perturbation performance degradation remains bounded and explicitly quantified

## 3. Execution Plan
1. Create the Phase 4 planning, reporting, source, and artifact structure.
2. Convert `GSE116256` from metadata-only dense text matrices into harmonized training-ready `AnnData`.
3. Prepare `GSE130756` as an external validation package with the same schema.
4. Add tissue annotation and malignancy-label derivation.
5. Define patient-aware train/validation/test splits and verify leakage safety.
6. Implement Phase 4 tissue fine-tuning initialized from Phase 3.
7. Implement a retention-aware evaluation comparing Phase 1, Phase 3, and Phase 4 checkpoints.
8. Generate a final Phase 4 report with both tissue-adaptation and perturbation-retention findings.

### 3.1 Pseudo-code

#### Task 1: Tissue Matrix Conversion
```text
for each GSE116256 dense matrix file:
    load dense gene-by-cell matrix
    transpose if needed to cells x genes
    recover patient_id and sample_id from filename
    attach standardized obs metadata
    build var using stable feature_id and gene_name
merge all samples into one harmonized AnnData
map genes to the Phase 1 scGPT vocabulary
write Phase_4/artifacts/data/GSE116256_tissue.h5ad
```

#### Task 2: Tissue Annotation
```text
load harmonized tissue AnnData
use metadata, known filenames, and marker rules to derive coarse cell_label
derive malignancy_label if feasible
flag unresolved cells as unknown rather than fabricating labels
write annotation summary tables and QC plots
```

#### Task 3: Patient-Aware Splitting
```text
group GSE116256 cells by patient_id
assign patients to train, validation, and test
verify no patient overlap across splits
assign GSE130756 cells to external_validation
write split manifests and update obs['split']
```

#### Task 4: Phase 4 Fine-Tuning
```text
load best Phase 3 checkpoint
load harmonized GSE116256 tissue AnnData
optionally load a replay subset from the Phase 3 perturbation dataset
build dataloaders by split
train on tissue or mixed tissue-plus-replay batches
save best and last checkpoints with metrics and config snapshots
```

#### Task 5: Retention-Aware Evaluation
```text
evaluate tissue-adapted Phase 4 checkpoint on held-out GSE116256 patients
evaluate the same checkpoint on the Phase 3 perturbation test set
compare against Phase 1 frozen and Phase 3 fine-tuned checkpoints
generate summary tables and plots for both adaptation and forgetting
```

## 4. Compliance Check
- Current phase folder used: `Phase_4`
- Plan-only confirmed: yes
- Pseudo-code included: yes
- Dependencies declared: yes

## 5. Dependencies
- Phase-level:
  - `scanpy`
  - `anndata`
  - `pandas`
  - `numpy`
  - `scipy`
  - `matplotlib`
  - `seaborn`
  - `scikit-learn`
  - `torch`
  - `scgpt`
- Inter-phase:
  - reuse `AIVC_DIPG`
  - reuse Phase 1 checkpoint and vocabulary
  - reuse Phase 3 best checkpoint and compact perturbation dataset
  - reuse Phase 2 extracted tissue cohorts and split manifests

## 6. Compliance and Readiness Notes
- Phase 4 is not implementation-ready until the human user reviews this plan and explicitly approves execution.
- The most important real blocker inherited from Phase 2 is that the tissue cohorts are not yet converted into training-ready matrices.
- The most important modeling caveat inherited from Phase 3 is that perturbation performance must be retained and not only replaced by patient-tissue specialization.

## 7. Open Questions / Issues
- Should Phase 4 treat `GSE116256` longitudinal samples from the same patient as belonging to the same split group? The default answer in this plan is yes.
- Should `GSE130756` remain purely external, or should part of it be used as validation for tissue adaptation? The default answer in this plan is to keep it purely external.
- Should replay-based retention be mandatory in the first Phase 4 implementation, or should it be an ablation? The default answer in this plan is to implement replay as an optional but strongly recommended path.
- Cell-type and malignancy labels may be partially incomplete in the public cohorts; unresolved cells should remain explicitly labeled as `unknown`.
