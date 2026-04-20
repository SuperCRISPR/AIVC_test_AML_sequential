# Phase 2 Plan

## 1. Research Report

### 1.1 Public AML Datasets
- `GSE200201`
  - Related work:
    - AML perturb-seq dataset used as the proof-of-concept perturbation training source.
  - Pros:
    - Directly relevant to perturbation-aware fine-tuning.
    - Archive is publicly accessible through NCBI FTP.
  - Cons:
    - Archive is large and may contain multiple supplementary layouts that must be inspected before conversion.
  - Applicability:
    - Core perturbation dataset for Phase 2 and Phase 3.
- `GSE116256`
  - Related work:
    - Multi-patient AML scRNA-seq cohort.
  - Pros:
    - Suitable for patient-aware tissue harmonization and leakage-safe splitting by patient.
    - Archive size is manageable.
  - Cons:
    - Patient/sample metadata normalization may require filename and supplementary-table inspection.
  - Applicability:
    - Core patient-tissue cohort for Phase 2 and Phase 4.
- `GSE130756`
  - Related work:
    - External AML validation cohort.
  - Pros:
    - Suitable for external validation without contaminating train/validation/test splits.
    - Archive size is manageable.
  - Cons:
    - May use a different supplementary format than `GSE116256`.
  - Applicability:
    - External validation dataset for Phase 2 readiness and later downstream confirmation.

### 1.2 Tooling and Workflow
- Use direct NCBI FTP download rather than GEOparse.
- Use `AnnData` as the canonical harmonized container.
- Use Scanpy-based preprocessing and QC with sparse-matrix preservation where possible.
- Use deterministic split generation and explicit manifest tables for leakage control.

## 2. Technical Plan

### 2.1 System Architecture
- Download layer:
  - fetch dataset archives
  - verify expected sizes
  - compute sha256 manifests
- Inspection and extraction layer:
  - list archive members
  - infer candidate matrix formats
  - extract archives into dataset-specific folders
- Harmonization layer:
  - parse count matrices or supported processed files
  - attach standardized metadata fields
  - compute QC metrics
  - write harmonized `.h5ad`
- Splitting layer:
  - split perturbation data by perturbation target
  - split tissue data by patient
  - isolate external validation
- Visualization and reporting layer:
  - generate QC/readiness plots
  - generate dataset/split summary tables
  - write execution results to `report.md`

### 2.2 Module Breakdown
- `phase2_common.py`
  - shared constants, path helpers, logging, manifests, and schema normalization
- `download_datasets.py`
  - archive download and manifest generation
- `inspect_archives.py`
  - archive member inspection and extraction
- `preprocess_datasets.py`
  - parser discovery, AnnData harmonization, QC, and processed-output writing
- `make_splits.py`
  - deterministic leakage-safe split assignment and validation
- `visualize_qc.py`
  - QC/readiness plots and summary tables
- `run_phase2.py`
  - end-to-end orchestration of Phase 2

### 2.3 Data Flow
1. Download GEO supplementary archives to `Phase_2/artifacts/raw/`.
2. Inspect archive members and extract files into `Phase_2/artifacts/extracted/`.
3. Detect parseable matrix formats and metadata tables.
4. Convert parseable inputs into harmonized `AnnData`.
5. Compute QC metrics and scGPT vocabulary overlap summaries.
6. Assign deterministic leakage-safe splits.
7. Generate QC figures, summary tables, and execution report inputs.

### 2.4 Dependencies
- Phase-level:
  - `scanpy`
  - `anndata`
  - `pandas`
  - `numpy`
  - `scipy`
  - `matplotlib`
  - `seaborn`
  - `umap`
  - `requests`
- Inter-phase:
  - Reuse `AIVC_DIPG`
  - Reuse Phase 1 scGPT vocabulary file for overlap analysis

## 3. Execution Plan
1. Create the Phase 2 documentation and artifact structure.
2. Implement archive download and manifest generation.
3. Implement archive inspection and extraction.
4. Implement parsers for supported matrix formats and metadata-table joins.
5. Harmonize datasets to the shared `AnnData` schema.
6. Generate split manifests with leakage checks.
7. Generate QC and readiness visualizations.
8. Execute the pipeline, validate outputs, and write the final report.

### 3.1 Pseudo-code

#### Task 1: Download
```text
for dataset in dataset_specs:
    query remote content length
    if local file exists and matches remote size:
        reuse file
    else:
        download with resume support
    compute sha256
    write download manifest row
```

#### Task 2: Inspect and Extract
```text
for archive in raw_archives:
    list tar members
    count file types and candidate matrix patterns
    write archive manifest
    extract members into dataset-specific folder
```

#### Task 3: Preprocess
```text
for dataset in extracted_datasets:
    search for parseable inputs
    if 10x triplets exist:
        load matrices
    elif h5ad or 10x h5 exists:
        load directly
    else:
        write metadata-only summary and continue
    attach metadata from filenames and joinable tables
    standardize obs and var schema
    compute QC metrics
    write harmonized h5ad and summary tables
```

#### Task 4: Splits
```text
if dataset is perturbation:
    group by perturbation_gene or sgRNA target
elif dataset is patient tissue:
    group by patient_id
elif dataset is external validation:
    assign external_validation
validate no overlap across split groups
write split manifests and update h5ad obs['split']
```

#### Task 5: Visualization and Reporting
```text
for processed dataset:
    generate QC histograms and split barplots
    generate PCA and UMAP if enough cells and genes
    generate scGPT vocabulary overlap plot
write summary tables
update report.md with actual execution outcomes
```

## 4. Compliance Check
- Current phase folder used: `Phase_2`
- Plan-only confirmed: no
- Pseudo-code included: yes
- Dependencies declared: yes

## 5. Open Questions / Issues
- Actual archive layouts must be confirmed after extraction.
- If a dataset lacks parseable count matrices, the phase will preserve manifests and generate metadata-only readiness outputs instead of fabricating processed matrices.
