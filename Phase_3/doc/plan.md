# Phase 3 Plan

## 1. Research Report

### 1.1 Primary Objective
- Goal:
  - fine-tune the pretrained AIVC backbone on perturb-seq data so the model can predict AML cell-state changes after genetic perturbation.
- Phase 3 output:
  - a perturbation-aware AML fine-tuning workflow built on scGPT
  - a compact training-ready perturbation dataset derived from `GSE200201`
  - a reproducible training/evaluation configuration system
  - evaluation and visualization outputs comparing frozen-pretrained and fine-tuned behavior

### 1.2 Existing Perturbation Modeling Methods
- `scGPT` perturbation tutorial
  - Pros:
    - Directly aligned with the deployed backbone from Phase 1.
    - Official perturbation-training path already exists.
    - Uses pretrained parameter loading and perturbation-specific training/evaluation utilities.
  - Cons:
    - Requires a GEARS-style perturbation data interface and additional dependencies.
    - Needs careful adaptation to the actual AML supplementary format rather than the tutorial datasets.
  - Applicability:
    - Selected as the primary implementation path for Phase 3.
- `GEARS`
  - Pros:
    - Strong perturbation-prediction baseline and reference data interface.
    - Useful for defining perturbation-specific metrics and split logic.
  - Cons:
    - Adds an extra runtime stack and data-processing path beyond the core scGPT objective.
    - Not the main pretrained foundation-model path requested by the project.
  - Applicability:
    - Use its data conventions and metric style; local imports now work, so GEARS-compatible data preparation is allowed where helpful, but GEARS itself remains optional for the first Phase 3 implementation.
- `CPA`
  - Pros:
    - Good conceptual baseline for perturbation-response modeling and out-of-distribution response prediction.
  - Cons:
    - Not built around the selected scGPT backbone.
    - Adds another model family and implementation branch without helping the main AIVC fine-tuning goal.
  - Applicability:
    - Reference-only method for discussion, not part of the initial Phase 3 implementation.
- `scGen` / related latent-shift methods
  - Pros:
    - Established perturbation prediction literature and useful baseline framing.
  - Cons:
    - Less aligned with pretrained foundation-model fine-tuning.
    - Weaker match to the project’s desire to reuse the AIVC/scGPT backbone.
  - Applicability:
    - Research reference only.

### 1.3 Research Conclusions
- Phase 3 should use `scGPT` as the only required training backbone.
- The implementation should borrow `GEARS` data and evaluation conventions but avoid making a GEARS baseline mandatory for the first deliverable.
- The training dataset should not be built from the current bloated `Phase_2/artifacts/processed/GSE200201.h5ad`.
- Instead, Phase 3 should rebuild a compact perturbation dataset directly from the extracted `GSE200201` single-perturbation RNA matrices plus protospacer call tables, keeping only guide-assigned cells.
- Training and evaluation must be perturbation-group aware, not cell-random.
- Evaluation should use multiple metric families, not a single reconstruction loss.

### 1.4 Local Phase 3 Constraints
- `Phase_3/AGENTS.md` adds the following requirements:
  - all hyperparameters must live in external JSON
  - one JSON file must contain both `test mode` and `real training mode`
  - the training script must expose a `test` flag with default `false`
  - training scripts must print prompt messages before and after training
  - the agent must not execute real training or long-running scripts; the human user should run them manually

## 2. Technical Plan

### 2.1 System Architecture
- Data preparation layer
  - rebuild a compact perturbation dataset from `Phase_2/artifacts/extracted/GSE200201`
  - keep only `MOLM13_RNAseq_single_*` samples
  - keep only cells with explicit protospacer calls
  - standardize perturbation metadata and split labels
- Model training layer
  - initialize from Phase 1 scGPT checkpoint
  - load shared hyperparameters from one JSON config
  - support `test mode` and `real training mode` without changing model structure
- Evaluation layer
  - compare frozen pretrained versus fine-tuned perturbation prediction
  - evaluate on held-out perturbation groups from the Phase 2 split manifests
  - write structured metrics and plots
- Reporting layer
  - save training configuration snapshot, metrics JSON/CSV, and figures
  - append execution results to `Phase_3/doc/log.md`
  - summarize findings in `Phase_3/doc/report.md`

### 2.2 Phase 3 Data Design
- Input source:
  - `Phase_2/artifacts/extracted/GSE200201`
- Included samples:
  - only `MOLM13_RNAseq_single_*`
- Excluded samples:
  - `RNAseq_combo_*`
  - `SHAREseq_*`
  - ATAC-only matrices
- Cell inclusion rule:
  - keep only cells present in `protospacer_calls.csv.gz`
- Perturbation mapping rule:
  - derive `sgRNA` from `feature_call`
  - derive `perturbation_gene` by stripping guide suffixes such as `_1`, `_2`, `_3`
  - if a cell has multiple guides, keep the joined perturbation label in sorted order with `|`
  - mark controls only if the parsed perturbation label matches one of:
    - `NTC`
    - `CTRL`
    - `CONTROL`
    - `NON_TARGETING`
    - `SAFE`
  - if no such controls exist in the compact dataset, continue data preparation but write `n_controls = 0` in the summary
  - evaluation must then use the train-set mean expression as a pseudo-control baseline for delta metrics
- Output training artifact:
  - `Phase_3/artifacts/data/GSE200201_called_cells.h5ad`
- Required schema:
  - `obs`:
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
  - `var`:
    - `gene_name`
    - `feature_id`
    - `id_in_vocab`

### 2.3 Module Breakdown
- `Phase_3/src/configs/phase3_scgpt_perturb.json`
  - one external config file with:
    - `common`
    - `test_mode`
    - `real_mode`
- `Phase_3/src/prepare_phase3_perturb_data.py`
  - rebuild compact called-cell dataset from extracted Phase 2 files
- `Phase_3/src/train_scgpt_perturb.py`
  - main training entrypoint
  - default-run CLI:
    - `--config`
    - `--test`
    - `--resume-checkpoint`
  - optional override CLI:
    - `--checkpoint-dir`
    - `--input-h5ad`
    - `--output-dir`
- `Phase_3/src/evaluate_scgpt_perturb.py`
  - evaluate frozen versus fine-tuned checkpoints on held-out perturbations
- `Phase_3/src/plot_phase3_results.py`
  - generate performance comparison and perturbation-readiness plots
- `Phase_3/src/run_phase3_smoke.py`
  - short non-training smoke check for config/data/model wiring only
- `README.md`
  - project-root workflow summary and standard command reference

### 2.4 Configuration Design
- `phase3_scgpt_perturb.json` must contain:
  - `common`
    - `seed`
    - `device`
    - `checkpoint_dir`
    - `vocab_path`
    - `gene_col`
    - `input_h5ad`
    - `output_dir`
    - `checkpoint_interval`
    - `output_subdir`
    - `split_ratio_train`
    - `split_ratio_validation`
    - `split_ratio_test`
    - `optimizer`
    - `learning_rate`
    - `weight_decay`
    - `scheduler`
    - `amp`
    - `gradient_accumulation_steps`
    - `early_stopping_patience`
    - `max_seq_len`
    - `min_cells_per_perturbation`
    - `min_genes_per_cell`
    - `min_cells_per_gene`
    - `metrics`
  - `test_mode`
    - `epochs`
    - `batch_size`
    - `max_train_cells`
    - `max_val_cells`
    - `max_test_cells`
  - `real_mode`
    - `epochs`
    - `batch_size`
    - `max_train_cells`
    - `max_val_cells`
    - `max_test_cells`
- The `--test true` flag must switch only the selected hyperparameter subsection.
- `--checkpoint-dir`, `--input-h5ad`, and `--output-dir` should have usable defaults from the JSON config so the user can run:
  - `python ./Phase_3/src/train_scgpt_perturb.py --test true`

### 2.5 Training and Evaluation Design
- Baselines:
  - frozen pretrained scGPT checkpoint
  - fine-tuned scGPT perturbation checkpoint
- Split policy:
  - rebuild the perturbation-group split logic inside Phase 3 from protospacer call counts
  - target an approximately `8:1:1` cell ratio for train:test:validation while keeping perturbation groups disjoint
  - no perturbation target overlap across train/validation/test
- Training objective:
  - perturbation-conditioned expression prediction using the official scGPT perturbation workflow as the reference implementation pattern
- Output directory policy:
  - both test and real training use the same shared output root
  - each run creates a timestamped subfolder in `yyyymmdd_hhmmss` format
  - each run subfolder contains:
    - `result`
    - `model`
    - `model/checkpoint`
- Checkpoint policy:
  - save `best_model.pt` and `last_model.pt` under `model`
  - save periodic checkpoints every 50 epochs under `model/checkpoint`
- Resume policy:
  - `--checkpoint-dir` refers to the Phase 1 pretrained checkpoint directory
  - resumed Phase 3 training uses a separate `--resume-checkpoint` argument
  - default `null` means no resumed training
- Required evaluation outputs:
  - `metrics.json`
  - `metrics.csv`
  - per-perturbation breakdown table
  - prediction-vs-truth plots
  - top perturbation performance plot
- Metric families:
  - overall prediction correlation
  - differential-expression recovery
  - top-k DE gene overlap
  - subgroup performance by perturbation frequency
  - control-versus-perturbed separation

## 3. Execution Plan
1. Rebuild compact perturbation training data from Phase 2 extracted files.
2. Create the JSON config with shared/common, test, and real training sections.
3. Implement the scGPT perturbation training script with human-run-only training execution.
4. Implement the evaluation and plotting scripts.
5. Run only smoke-level validation locally; do not run actual training.
6. Hand the training commands to the human user for manual execution.

### 3.1 Pseudo-code

#### Task 1: Compact Perturbation Data Build
```text
load each MOLM13_RNAseq_single triplet
load matching protospacer_calls table
keep only barcodes with protospacer assignments
parse sgRNA and perturbation_gene
attach sample_id, cell_line_id, split
align genes to scGPT vocabulary
write one compact h5ad for Phase 3 training
```

#### Task 2: Config and Mode Handling
```text
load phase3_scgpt_perturb.json
read common settings
if --test true:
    merge common + test_mode
else:
    merge common + real_mode
if checkpoint/input/output overrides are omitted:
    use the defaults stored in the JSON config
print selected mode and resolved hyperparameters
```

#### Task 3: Training
```text
load compact perturbation h5ad
build dataloaders from split labels
load pretrained scGPT checkpoint
if --resume-checkpoint is provided:
    load the saved Phase 3 state dict on top of the base model
initialize perturbation-aware training path
train with validation monitoring
save best and last checkpoints
save periodic checkpoints every 50 epochs
write training logs and summary metrics
print start and end status messages
```

#### Task 4: Evaluation
```text
load frozen pretrained checkpoint
load fine-tuned checkpoint
run both on held-out test perturbations
compute multiple metric families
write metrics tables and JSON
generate comparison plots
```

#### Task 5: Human-Run Workflow
```text
agent runs syntax/import/small-shape smoke checks only
agent does not run full training
agent writes manual command examples into report.md
human runs --test true first, then full training if desired
```

## 4. Compliance Check
- Current phase folder used: `Phase_3`
- Plan-only confirmed: yes
- Pseudo-code included: yes
- Dependencies declared: yes

## 5. Open Questions / Issues
- The current `GSE200201.h5ad` from Phase 2 should not be used directly for training because it still contains the raw barcode universe rather than only guide-assigned cells.
- The user has manually installed `torch_geometric` into `AIVC_DIPG`, so GEARS-compatible utilities are now available.
- In the current agent sandbox, `torch.cuda.is_available()` may still return `False` even though the user’s own terminal has confirmed GPU access; training-device validation should therefore be done by the user in their shell.
- Smoke preparation can reveal `n_controls = 0`; this is allowed, but delta-style evaluation must use a documented pseudo-control baseline from the train-set mean.
- The earlier near `1:1` train:test cell ratio was caused by a perturbation-group split inherited from Phase 2 that was not cell-balanced; Phase 3 now rebuilds the split map to target `8:1:1` by perturbation-group cell counts.
- The duplicate-`var_names` warning came from using non-unique gene symbols as `AnnData.var_names`; Phase 3 should instead use unique `feature_id` values as `var_names` and keep `gene_name` as metadata.
- Actual long-running training must be performed manually by the human user, not by the agent.

## 6. References
- scGPT repository: https://github.com/bowang-lab/scGPT
- scGPT perturbation tutorial: https://scgpt.readthedocs.io/en/latest/tutorial_perturbation.html
- GEARS repository: https://github.com/snap-stanford/GEARS
- GEARS paper: https://www.nature.com/articles/s41587-023-01905-6
- CPA repository: https://github.com/facebookresearch/CPA

Human's review:
关于`torch_geometric` missing问题，已经手动解决。现在AIVC_DIPG中应当包含。
首先对conda环境AIVC_DIPG进行了如下检查：
```python
import torch
print(torch.__version__)                # 2.2.0+cu121
print(torch.cuda.is_available())        # True
print(torch.cuda.get_device_name(0))    # NVIDIA GeForce RTX 3090
print(torch.cuda.device_count())        # 1
print(torch.version.cuda)               # 12.1
```
python版本：3.9.25

尝试安装：
```
pip install pyg_lib torch_scatter torch_sparse torch_cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
pip install torch-geometric
```
测试：
```python
import torch_geometric
```
成功运行，安装成功
