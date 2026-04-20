# Phase 1 Plan

## 1. Research Report

### 1.1 Candidate Pretrained Models
- `scGPT`
  - Pros:
    - Designed for single-cell transcriptomics.
    - Supports scRNA-seq-first workflows.
    - Provides documented perturbation-oriented workflows.
    - Practical local deployment path for inference and later fine-tuning.
  - Cons:
    - Checkpoint management and gene vocabulary alignment must be handled carefully.
    - GPU behavior may vary across local environments.
  - Applicability:
    - Best fit for Phase 1 deployment and later AML perturbation adaptation.
- `Geneformer`
  - Pros:
    - Strong pretrained transformer foundation for transcriptomics.
    - Includes in silico perturbation utilities.
  - Cons:
    - Workflow is less direct for the selected proof-of-concept deployment path.
    - Operational path for this project is less straightforward than scGPT.
  - Applicability:
    - Good benchmark or secondary baseline, but not the default deployment target.
- `scFoundation`
  - Pros:
    - Large-scale single-cell foundation model.
    - Relevant for future comparison.
  - Cons:
    - More deployment complexity for the current proof-of-concept.
    - Less aligned with the immediate need for a practical perturbation-ready baseline.
  - Applicability:
    - Reference baseline only for now.

### 1.2 Deployment Choice
- Selected model: `scGPT`.
- Default checkpoint: `blood`.
- Fallback checkpoint: `whole-human`.
- Phase 1 deployment depth: inference-only.

## 2. Technical Plan

### 2.1 System Architecture
- Environment layer:
  - create conda environment `AIVC_DIPG`
  - install inference-only dependencies
- Runtime validation layer:
  - detect Python, package, and CUDA visibility
  - write machine-readable runtime reports
- Model smoke-test layer:
  - load a scGPT checkpoint
  - align a small `AnnData` object with the model vocabulary
  - run one lightweight inference-style pass
  - save outputs and status under artifacts

### 2.2 Module Breakdown
- `environment.yml`
  - declares Phase 1 dependency set
- `check_runtime.py`
  - validates environment and hardware visibility
- `run_scgpt_smoke_test.py`
  - validates checkpoint loading and a minimal inference path

### 2.3 Data Flow
1. Create or update the conda environment.
2. Validate imports and runtime metadata.
3. Acquire checkpoint artifacts.
4. Create or load a small `AnnData` object.
5. Run a minimal scGPT load and inference path.
6. Save runtime and smoke-test outputs.

### 2.4 Dependencies
- Phase-level:
  - Python 3.9
  - scgpt
  - torch
  - scanpy
  - anndata
  - numpy
  - pandas
  - scipy
  - scikit-learn
  - matplotlib
- Inter-phase:
  - Phase 2 and later will reuse the `AnnData` contract and the `AIVC_DIPG` environment.

## 3. Execution Plan
1. Create the Phase 1 folder structure and documents.
2. Create the inference-only environment specification.
3. Implement runtime inspection.
4. Implement the scGPT smoke test.
5. Build or update `AIVC_DIPG`.
6. Install dependencies and acquire checkpoints.
7. Run runtime validation and smoke tests.
8. Record results in `log.md` and `report.md`.

### 3.1 Pseudo-code

#### Task 1: Environment Preparation
```text
if conda environment AIVC_DIPG does not exist:
    create it from environment.yml
else:
    update it from environment.yml
verify required imports inside AIVC_DIPG
```

#### Task 2: Runtime Validation
```text
collect python version
collect package versions
collect torch cuda visibility
collect device name if available
write results to Phase_1/artifacts/runtime/runtime_report.json
if require_gpu is true and cuda is unavailable:
    exit with non-zero status
```

#### Task 3: Smoke Test
```text
load checkpoint metadata from checkpoint directory
load or generate a small AnnData object
align genes with the checkpoint vocabulary
instantiate a lightweight scGPT inference path
run one embedding or forward pass
write shapes, overlap statistics, and status to artifacts
```

#### Task 4: Reporting
```text
append execution outcomes to log.md
summarize deployment success, blockers, and next actions in report.md
update general_report.md with actual Phase 1 outcome
```

## 4. Compliance Check
- Current phase folder used: `Phase_1`
- Plan-only confirmed: no
- Pseudo-code included: yes
- Dependencies declared: yes

## 5. Open Questions / Issues
- CUDA availability must be confirmed from the final execution environment.
- Checkpoint retrieval may require network-enabled execution approval.
