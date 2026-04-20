# Phase 5 Plan

## 1. Research Report

### 1.1 Primary Objective
- Goal:
  - build a unified evaluation and interpretation layer for comparing model predictive ability across training stages, datasets, patients, cell states, and perturbation tasks.
- Phase 5 output:
  - a cross-stage model evaluation framework
  - stricter perturbation-retention and generalization metrics
  - patient- and cell-state-aware perturbation-response heterogeneity analysis
  - clustering and visualization outputs that can support biological interpretation

### 1.2 Motivation
- Phase 3 showed strong perturbation fine-tuning performance, but the current evaluation may be too close to expression reconstruction and may overestimate true counterfactual generalization.
- Phase 4 introduces patient-tissue adaptation, which may improve tissue representation but can cause catastrophic forgetting of perturbation knowledge.
- The project therefore needs a dedicated phase that does not train another model first, but instead compares model behavior across:
  - pretrained model
  - perturbation fine-tuned model
  - perturbation plus tissue fine-tuned model
  - different datasets
  - different patients
  - different cell states
  - different perturbation targets

### 1.3 Key Biological Questions
- Do different patients show different predicted response patterns to the same perturbation?
- Do different cell states within the same patient, such as proliferating cells versus normal-like cells, show larger perturbation-response differences than differences between patients?
- Do predicted perturbation-response patterns cluster into mechanistic subgroups?
- Can those subgroups suggest distinct AML disease mechanisms or patient-specific therapeutic vulnerabilities?
- Does tissue fine-tuning preserve, improve, or damage perturbation-response predictions learned in Phase 3?

### 1.4 Evaluation Philosophy
- Phase 5 should not rely on a single metric.
- Evaluation must separate:
  - reconstruction quality
  - counterfactual perturbation prediction
  - external cohort transfer
  - patient-level generalization
  - cell-state-level generalization
  - perturbation-retention after additional fine-tuning
- Evaluation should include simple baselines so that the scGPT checkpoints are not only compared against each other.

### 1.5 Research Conclusions
- Phase 5 should be an evaluation, analysis, and visualization phase.
- Phase 5 should consume artifacts from Phases 1 through 4 and should not modify earlier phase outputs.
- The primary model comparison should include:
  - `phase1_frozen`
  - `phase3_perturb_finetuned`
  - `phase4_tissue_adapted`
- The primary biological analysis should compare perturbation-response deltas across patient identity, cell state, and perturbation target.

## 2. Technical Plan

### 2.1 System Architecture
- Artifact discovery layer
  - locate Phase 1 pretrained checkpoint
  - locate Phase 3 best perturbation checkpoint
  - locate Phase 4 best tissue-adapted checkpoint
  - locate Phase 3 perturbation dataset and Phase 4 tissue datasets
- Unified prediction layer
  - run each model on standardized evaluation tasks
  - save prediction matrices, target matrices, metadata, and selected genes
- Metric layer
  - compute reconstruction metrics
  - compute perturbation delta metrics
  - compute retention metrics
  - compute patient-aware and cell-state-aware stratified metrics
- Heterogeneity analysis layer
  - compute perturbation-response vectors
  - compare within-patient versus between-patient distances
  - compare within-cell-state versus between-cell-state distances
  - cluster perturbation-response profiles
- Visualization layer
  - generate heatmaps, distance matrices, UMAP/PCA plots, dendrograms, volcano-like delta plots, and summary dashboards
- Reporting layer
  - write tables, figures, statistical summaries, and interpretation notes to `Phase_5/doc/report.md`

### 2.2 Input Artifacts
- Phase 1:
  - `Phase_1/artifacts/checkpoints/blood`
- Phase 3:
  - `Phase_3/artifacts/data/GSE200201_called_cells.h5ad`
  - `Phase_3/artifacts/eval/metrics.csv`
  - `Phase_3/artifacts/eval/perturbation_metrics.csv`
  - latest or user-selected Phase 3 model checkpoint. default: `Phase_3/artifacts/output/20260416_204941/model/best_model.pt`
- Phase 4:
  - `Phase_4/artifacts/data/GSE116256_tissue.annotated.h5ad`
  - optional `Phase_4/artifacts/data/GSE130756_external.annotated.h5ad`
  - latest or user-selected Phase 4 model checkpoint. default: `Phase_4/artifacts/output/20260417_133037/model/best_model.pt`
  - `Phase_4/artifacts/eval/tissue_metrics.csv`
  - `Phase_4/artifacts/eval/patient_metrics.csv`
  - `Phase_4/artifacts/eval/retention_summary.csv`

### 2.3 Output Structure
- `Phase_5/doc/plan.md`
- `Phase_5/doc/log.md`
- `Phase_5/doc/report.md`
- `Phase_5/src/`
- `Phase_5/artifacts/predictions/`
- `Phase_5/artifacts/metrics/`
- `Phase_5/artifacts/tables/`
- `Phase_5/artifacts/figures/`
- `Phase_5/artifacts/reports/`

### 2.4 Module Breakdown
- `Phase_5/src/configs/phase5_evaluation.json`
  - model paths, dataset paths, perturbation targets, selected genes, evaluation modes, and plotting settings
- `Phase_5/src/discover_phase5_inputs.py`
  - locate and validate required Phase 1-4 artifacts
- `Phase_5/src/run_cross_stage_predictions.py`
  - run standardized prediction tasks for Phase 1, Phase 3, and Phase 4 checkpoints
- `Phase_5/src/evaluate_cross_stage_models.py`
  - compute model-level, dataset-level, patient-level, cell-state-level, and perturbation-level metrics
- `Phase_5/src/evaluate_perturbation_retention.py`
  - compare Phase 3 and Phase 4 perturbation predictions on the same Phase 3 held-out perturbation task
- `Phase_5/src/analyze_response_heterogeneity.py`
  - compute perturbation-response delta vectors and compare patient versus cell-state heterogeneity
- `Phase_5/src/cluster_response_patterns.py`
  - cluster perturbation-response vectors and identify response modules or patient subgroups
- `Phase_5/src/plot_phase5_results.py`
  - generate heatmaps, dendrograms, UMAP/PCA plots, distance boxplots, and summary dashboards
- `Phase_5/src/run_phase5.py`
  - orchestrate artifact discovery, prediction, metrics, heterogeneity analysis, clustering, plotting, and report-table generation

### 2.5 Evaluation Tasks
- Task A: Cross-stage tissue reconstruction
  - Dataset: held-out `GSE116256` patient tissue cells.
  - Models:
    - `phase1_frozen`
    - `phase3_perturb_finetuned`
    - `phase4_tissue_adapted`
  - Metrics:
    - MSE
    - MAE
    - Pearson mean-expression correlation
    - patient-stratified metrics
    - cell-state-stratified metrics
- Task B: Perturbation retention
  - Dataset: Phase 3 held-out perturbation test split.
  - Models:
    - `phase1_frozen`
    - `phase3_perturb_finetuned`
    - `phase4_tissue_adapted`
  - Metrics:
    - perturbation MSE and MAE
    - `pearson_delta_vs_ctrl`
    - top-k delta gene overlap
    - per-perturbation performance loss from Phase 3 to Phase 4
- Task C: External cohort transfer
  - Dataset: `GSE130756`, if converted.
  - Models:
    - same three model stages
  - Metrics:
    - reconstruction metrics
    - patient-level metrics
    - dataset-shift diagnostics
- Task D: Patient-specific perturbation-response heterogeneity
  - Dataset: patient tissue cells.
  - Input grouping:
    - `patient_id`
    - perturbation target
  - Response vector:
    - predicted expression after perturbation minus patient/control baseline expression
  - Metrics:
    - pairwise distances between patient-specific response vectors
    - within-patient versus between-patient variance
    - perturbation-response clustering by patient
- Task E: Cell-state-specific perturbation-response heterogeneity
  - Dataset: patient tissue cells.
  - Input grouping:
    - `patient_id`
    - `cell_label`
    - `malignancy_label`
    - optional proliferative state marker score
  - Response vector:
    - predicted expression after perturbation minus cell-state baseline expression
  - Metrics:
    - distances between cell-state-specific response vectors
    - same-patient different-cell-state distance
    - same-cell-state different-patient distance
    - variance partitioning by patient and cell state
- Task F: Mechanistic subgroup discovery
  - Dataset: response vectors from Tasks D and E.
  - Methods:
    - hierarchical clustering
    - Leiden clustering on response-vector nearest-neighbor graph
    - PCA/UMAP on perturbation-response vectors
    - marker or pathway enrichment on cluster-specific delta genes where feasible
  - Outputs:
    - response modules
    - patient subgroup assignments
    - perturbation target subgroup summaries

### 2.6 Baseline Models and Controls
- Model baselines:
  - Phase 1 frozen pretrained checkpoint
  - Phase 3 perturbation fine-tuned checkpoint
  - Phase 4 tissue-adapted checkpoint
- Simple non-neural baselines:
  - global train mean expression
  - patient mean expression
  - cell-state mean expression
  - control mean expression
  - k-nearest-neighbor expression baseline in PCA space
- Interpretation rule:
  - a model should be considered useful only if it beats simple baselines on the relevant evaluation task.

### 2.7 Heterogeneity Metrics
- Pairwise response distance:
  - Euclidean distance on selected delta genes
  - cosine distance on response direction
  - correlation distance on response profile
- Group comparison:
  - average within-patient distance
  - average between-patient distance
  - average within-cell-state distance
  - average between-cell-state distance
- Variance partitioning:
  - fraction of response variance explained by `patient_id`
  - fraction explained by `cell_label`
  - fraction explained by `malignancy_label`
  - fraction explained by perturbation target
- Stability checks:
  - bootstrap cells within each patient/state group
  - compute confidence intervals for distance estimates
  - exclude groups with too few cells

### 2.8 Visualization Design
- Model comparison:
  - grouped barplots for MSE, MAE, and Pearson metrics
  - line plots showing metric changes across Phase 1, Phase 3, and Phase 4
- Retention analysis:
  - heatmap of per-perturbation metric loss or gain after Phase 4
  - scatter plot of Phase 3 versus Phase 4 perturbation performance
  - ranked barplot of perturbations with the largest forgetting
- Patient-response heterogeneity:
  - patient-by-patient distance heatmap for each perturbation
  - clustered heatmap of patient response vectors
  - UMAP or PCA of response vectors colored by patient and perturbation target
- Cell-state heterogeneity:
  - cell-state-by-cell-state distance heatmap
  - boxplot comparing same-patient/different-state versus different-patient/same-state distances
  - proliferation-state response heatmap
- Mechanistic subgroup analysis:
  - dendrogram of response modules
  - heatmap of top delta genes per response cluster
  - pathway or marker summary table if gene-set analysis is feasible
- Final dashboard:
  - combined PDF or HTML-style figure index with links to all major outputs

## 3. Execution Plan
1. Create Phase 5 folder structure, config, and shared utilities.
2. Implement input discovery and artifact validation.
3. Implement cross-stage model prediction wrappers.
4. Implement model-level, patient-level, cell-state-level, and perturbation-level metrics.
5. Implement perturbation-retention analysis comparing Phase 3 and Phase 4.
6. Implement patient and cell-state response-vector extraction.
7. Implement distance, clustering, and variance-partitioning analyses.
8. Implement plotting scripts for heatmaps, UMAP/PCA, metric comparisons, and dashboards.
9. Run Phase 5 only after Phase 4 has produced a validated tissue-adapted checkpoint.
10. Write final report with quantitative comparisons, biological interpretation, caveats, and next-step recommendations.

### 3.1 Pseudo-code

#### Task 1: Artifact Discovery
```text
load phase5_evaluation.json
resolve phase1 checkpoint path
resolve phase3 checkpoint path
resolve phase4 checkpoint path
check required h5ad and metrics files
write discovered artifact manifest
if phase4 checkpoint missing:
    stop before prediction and report missing dependency
```

#### Task 2: Cross-Stage Prediction
```text
for model_stage in [phase1_frozen, phase3_perturb_finetuned, phase4_tissue_adapted]:
    load checkpoint
    for dataset_task in selected evaluation tasks:
        load standardized AnnData
        select shared in-vocabulary genes
        run prediction
        write prediction matrix and metadata
```

#### Task 3: Model-Level Metrics
```text
for each prediction result:
    compute mse and mae
    compute pearson_mean_expression
    stratify by dataset, patient_id, cell_label, malignancy_label
    write metrics tables
```

#### Task 4: Perturbation Retention
```text
load Phase 3 perturbation test cells
evaluate phase1, phase3, phase4 checkpoints on identical split
compute perturbation-level delta metrics
for each perturbation:
    compute phase4_minus_phase3 metric change
rank perturbations by forgetting severity
write retention summary tables and plots
```

#### Task 5: Response Heterogeneity
```text
for each perturbation target:
    for each patient or cell-state group:
        compute baseline expression vector
        compute predicted perturbed expression vector
        response_delta = predicted_perturbed - baseline
    compute pairwise distances between response_delta vectors
    compare patient-group distances against cell-state-group distances
    bootstrap cells to estimate uncertainty
```

#### Task 6: Clustering and Visualization
```text
stack response_delta vectors into matrix
run PCA and UMAP
run hierarchical clustering and Leiden clustering
generate heatmaps and dendrograms
generate distance boxplots and patient/state response maps
write figure manifest and summary report tables
```

## 4. Compliance Check
- Current phase folder used: `Phase_5`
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
  - `scikit-learn`
  - `matplotlib`
  - `seaborn`
  - `torch`
  - `scgpt`
- Optional:
  - `statsmodels` for variance partitioning and regression tests
  - `gseapy` or equivalent enrichment package if pathway analysis is added
- Inter-phase:
  - requires validated Phase 3 perturbation model outputs
  - requires validated Phase 4 tissue-adapted checkpoint and annotated tissue data

## 6. Open Questions / Issues
- Phase 5 should not run full analyses until a Phase 4 tissue-adapted model checkpoint is available.
- The exact list of perturbation targets to test on patient tissue must be selected to keep runtime manageable.
- Counterfactual perturbation prediction in patient tissue may require additional modeling support if the current scGPT input path cannot represent arbitrary perturbation targets for non-perturb-seq tissue cells robustly.
- Cell-state labels from public AML cohorts may be incomplete or noisy; uncertainty should be included in interpretation.
- Group-level response distances require minimum cell counts per patient/state/perturbation group; sparse groups should be excluded or marked low confidence.

## 7. Revision 2026-04-20 Based on User Feedback

### 7.1 User-Requested Scope Refinement
- Compare Phase 3 and Phase 4 directly for:
  - `same_patient_diff_state / diff_patient_same_state` ratio
  - bootstrap stability under repeated resampling within the same patient-state group
  - external cohort transfer on `GSE130756`
- Keep same-state cross-patient consistency and same-patient cross-state separation in the core Phase 5 heterogeneity analysis.
- Keep bootstrap stability as a separate script:
  - `Phase_5/src/bootstrap_validation.py`
  - outputs under `Phase_5/artifacts/bootstrap_validation/`
- Keep external cohort transfer as a separate script:
  - `Phase_5/src/external_validation.py`
  - outputs under `Phase_5/artifacts/external_validation/`
- README usage must stay aligned with the final CLI and prerequisites.

### 7.2 Review Findings That Must Be Resolved Before Claiming Completion
- `external_validation.py` currently evaluates only:
  - `phase3_perturb_finetuned`
  - `phase4_tissue_adapted`
- The Phase 1 frozen checkpoint is not included in the external validation path even though the Phase 5 plan and current user request require a three-model comparison.
- The current external annotated file at `Phase_4/artifacts/data/GSE130756_external.annotated.h5ad` contains only a reduced subset:
  - `5000` cells
  - `5` patients
- In that current external file, each patient has only one `analysis_state`, so `same_patient_diff_state` pairs do not exist and the external generalization-ratio branch cannot produce the intended ratio signal.
- The current `external_validation.py` logic will reuse an existing external `.h5ad` file without checking whether it is a reduced test subset or a full cohort artifact.
- The current runtime environment supports CUDA builds in PyTorch, but the active shell session cannot access the NVIDIA driver, so all current checks fall back to CPU.

### 7.3 Revised Execution Plan for the Pending Fixes
1. Update `external_validation.py` so the external comparison includes:
   - `phase1_frozen`
   - `phase3_perturb_finetuned`
   - `phase4_tissue_adapted`
2. Add an explicit safeguard in `external_validation.py` to detect reduced external cohorts and report when the current `.h5ad` cannot support the requested ratio analysis.
3. Decide whether external validation should:
   - force regeneration of `GSE130756_external.annotated.h5ad`, or
   - accept a user-specified external `.h5ad` path, or
   - abort when only a reduced subset is present.
4. Reconcile README Phase 5 instructions with the final prerequisites:
   - `evaluate_perturbation_retention.py` must run before either new script because both rely on `top20_selected_perturbations.csv`
   - `analyze_response_heterogeneity.py` must run before `bootstrap_validation.py` because bootstrap ratio computation reuses `patient_state_pairwise_distances.csv`
5. Re-run syntax validation after edits.
6. Leave long-running manual executions to the human user in `AIVC_DIPG`.

### 7.4 Pseudo-code for the Pending Fixes
```text
load external cohort h5ad
if external h5ad exists:
    inspect cell count, patient count, and patient-state multiplicity
    if patient_state multiplicity is insufficient:
        write warning summary and skip ratio branch or abort with actionable message

for model_stage in [phase1_frozen, phase3_perturb_finetuned, phase4_tissue_adapted]:
    load checkpoint
    compute external reconstruction metrics
    compute external perturbation response deltas
    compute pairwise distance categories
    if same_patient_diff_state and diff_patient_same_state both exist:
        compute external generalization ratio
    else:
        write empty ratio output with explanation

write explicit run-order notes:
    retention -> heterogeneity -> bootstrap -> external validation
```
