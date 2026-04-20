# Phase 4 Report

## Summary
- Tasks completed:
  - Reviewed the root-level project documents under `doc/`.
  - Reviewed the `plan.md`, `report.md`, and `log.md` files under `Phase_1/doc`, `Phase_2/doc`, and `Phase_3/doc`.
  - Reviewed the real artifact status inherited from Phases 2 and 3 before defining Phase 4.
  - Implemented the Phase 4 source scaffold under `Phase_4/src/`.
  - Added the Phase 4 config, common utilities, tissue preparation, annotation, training, evaluation, plotting, and smoke-validation entrypoints.
  - Ran Python syntax validation for all Phase 4 scripts.
  - Ran a bounded smoke pass that successfully produced Phase 4 tissue-preparation and annotation artifacts for a small `GSE116256` subset.
  - Human user completed Phase 4 tissue training and final Phase 4 evaluation.
  - Phase 4 evaluation and plotting artifacts are now available under `Phase_4/artifacts/eval` and `Phase_4/artifacts/figures`.
- Milestones reached:
  - Phase 4 scope is now defined as multi-patient tissue adaptation on top of the Phase 3 perturbation-aware checkpoint.
  - The main inherited blocker has been identified clearly: `GSE116256` and `GSE130756` were metadata-only at the end of Phase 2 and require Phase 4 matrix conversion logic before real tissue training can begin.
  - The Phase 4 code scaffold now exists and has been exercised through full tissue training and evaluation.

## Current Inherited State
- From Phase 1:
  - `AIVC_DIPG` is available and scGPT deployment is complete.
  - The default pretrained checkpoint remains `Phase_1/artifacts/checkpoints/blood`.
- From Phase 2:
  - `GSE200201` was processed successfully for perturbation work.
  - `GSE116256` and `GSE130756` were downloaded and extracted successfully, but full matrix conversion was deferred.
  - Available tissue-cohort summaries indicate:
    - `GSE116256`: `41,090` cells, `43` samples, `24` patients.
    - `GSE130756`: `450,000` cells, `45` samples, `43` patients.
- From Phase 3:
  - A compact perturbation dataset was built successfully:
    - `37,638` cells
    - `36,717` genes
    - `1,627` perturbation groups
    - `1,377` control cells
  - A Phase 3 fine-tuning and evaluation workflow now exists.
  - Under the current evaluation protocol, the Phase 3 fine-tuned checkpoint strongly outperforms the frozen pretrained baseline.

## Key Phase 4 Decisions
- The default Phase 4 initialization target will be the best Phase 3 checkpoint, not the frozen Phase 1 checkpoint.
- Phase 4 will focus on `GSE116256` as the training tissue cohort.
- `GSE130756` will remain external validation by default.
- Patient identity, not individual cells, will define training, validation, and test splits.
- Perturbation retention must be evaluated explicitly after tissue adaptation.
- The first Phase 4 implementation keeps the scGPT backbone unchanged and adds no new submodel; adaptation is handled through data preparation, Phase 3 checkpoint initialization, optional replay, and Phase 4 evaluation logic.

## Implemented Files
- `Phase_4/src/configs/phase4_scgpt_tissue.json`
- `Phase_4/src/phase4_common.py`
- `Phase_4/src/prepare_phase4_tissue_data.py`
- `Phase_4/src/annotate_phase4_tissue.py`
- `Phase_4/src/train_scgpt_tissue.py`
- `Phase_4/src/evaluate_scgpt_tissue.py`
- `Phase_4/src/plot_phase4_results.py`
- `Phase_4/src/run_phase4_smoke.py`

## Current Validation Status
- Completed successfully:
  - Python syntax validation for all new Phase 4 scripts.
  - Bounded `GSE116256` smoke preparation.
  - Bounded `GSE116256` smoke annotation.
  - Python syntax validation for the low-memory refactor of `Phase_4/src/evaluate_scgpt_tissue.py`.
- Smoke artifacts created:
  - `Phase_4/artifacts/smoke/GSE116256_tissue_smoke.h5ad`
  - `Phase_4/artifacts/smoke/GSE116256_tissue_smoke.summary.json`
  - `Phase_4/artifacts/smoke/GSE116256_tissue_smoke.annotated.h5ad`
  - `Phase_4/artifacts/smoke/GSE116256_tissue_smoke.annotated.summary.json`
- Not completed within the quick-validation window:
  - The full `run_phase4_smoke.py` path, including bounded test-mode training, did not finish within a short smoke-check window because even the bounded Phase 4 flow still streams dense tissue matrices from disk before the training step.
  - This is recorded as a partial smoke pass, not as a completed end-to-end Phase 4 training validation.
  - A later low-memory refactor was applied to `Phase_4/src/evaluate_scgpt_tissue.py` after a human-run evaluation was terminated with `Killed` during retention evaluation. The refactor first reduced the main Phase 4 evaluation memory peak, then a second follow-up refactor replaced the high-memory Phase 3 retention subprocess with a Phase 4-local low-memory retention implementation that uses sequential model loading, explicit memory cleanup, and a reduced retention batch size. Definitive confirmation still requires a manual user rerun in `AIVC_DIPG`.

## Phase 4 Evaluation Results
- Evaluation outputs reviewed:
  - `Phase_4/artifacts/eval/tissue_metrics.csv`
  - `Phase_4/artifacts/eval/patient_metrics.csv`
  - `Phase_4/artifacts/eval/retention_summary.csv`
  - `Phase_4/artifacts/eval/retention_phase3/metrics.csv`
  - `Phase_4/artifacts/eval/retention_phase4/metrics.csv`
  - `Phase_4/artifacts/eval/retention_phase3/perturbation_metrics.csv`
  - `Phase_4/artifacts/eval/retention_phase4/perturbation_metrics.csv`
  - `Phase_4/artifacts/figures/tissue_mse.png`
  - `Phase_4/artifacts/figures/tissue_mae.png`
  - `Phase_4/artifacts/figures/tissue_pearson_mean_expression.png`
  - `Phase_4/artifacts/figures/patient_pearson_mean_expression.png`
  - `Phase_4/artifacts/figures/retention_mse.png`
  - `Phase_4/artifacts/figures/retention_mae.png`
  - `Phase_4/artifacts/figures/retention_pearson_mean_expression.png`
- Tissue adaptation result:
  - Held-out tissue test set size: `4,270` cells.
  - The three compared models were:
    - `phase1_frozen`
    - `phase3_finetuned`
    - `phase4_tissue_adapted`
  - Tissue-level metrics:
    - `phase1_frozen`: `mse = 48.431461`, `mae = 1.579548`, `pearson_mean_expression = -0.993364`
    - `phase3_finetuned`: `mse = 1.349336e-06`, `mae = 0.001161`, `pearson_mean_expression = 0.999999999854`
    - `phase4_tissue_adapted`: `mse = 1.296985e-06`, `mae = 0.000574`, `pearson_mean_expression = 0.999999999985`
  - Relative to the Phase 3 checkpoint, the Phase 4 tissue-adapted model improved:
    - tissue MSE by approximately `3.88%`
    - tissue MAE by approximately `50.55%`
  - Patient-level metrics show the same ranking across all three held-out test groups in `patient_metrics.csv`:
    - `BM5-34p38n`
    - `MUTZ3`
    - `OCI-AML3`
  - Figure interpretation:
    - `tissue_mse.png`, `tissue_mae.png`, and `tissue_pearson_mean_expression.png` clearly show that both fine-tuned models strongly outperform the frozen pretrained model, and Phase 4 is slightly better than Phase 3 on the tissue task.
    - `patient_pearson_mean_expression.png` shows the same pattern at the held-out group level: Phase 1 is strongly negative, while Phase 3 and Phase 4 are both extremely close to `1.0`.
- Perturbation retention result:
  - Retention metrics on the Phase 3 perturbation task:
    - `phase1_frozen`: `mse = 921.794312`, `mae = 9.315512`, `pearson_mean_expression = -0.991408`
    - `phase3_finetuned`: `mse = 1.308881e-06`, `mae = 0.001141`, `pearson_mean_expression = 0.999999999976`
    - `phase4_tissue_adapted`: `mse = 2.566794e-05`, `mae = 0.001402`, `pearson_mean_expression = 0.999999999990`
  - Relative to the Phase 3 checkpoint, the Phase 4 tissue-adapted model shows:
    - a retention MSE increase of approximately `1861.06%`
    - a retention MAE increase of approximately `22.91%`
    - almost unchanged mean-expression correlation
  - Per-perturbation retention comparison:
    - Phase 4 is worse than Phase 3 on `157/157` perturbations for `mse`
    - Phase 4 is worse than Phase 3 on `125/157` perturbations for `mae`
    - Phase 4 is worse than Phase 3 on `157/157` perturbations for `pearson_delta_vs_ctrl`
    - `topk_delta_overlap` stayed unchanged at `1.0` for all perturbations
  - Figure interpretation:
    - `retention_mse.png` and `retention_mae.png` show that Phase 4 remains vastly better than Phase 1, but no longer matches the Phase 3 checkpoint on perturbation retention.
    - `retention_pearson_mean_expression.png` remains visually near-perfect for both Phase 3 and Phase 4, so it hides the more subtle retention loss captured by error metrics.

## Overall Assessment
- Phase 4 met the engineering expectation only partially.
- Positive outcome:
  - Yes, Phase 4 achieved its main immediate objective of improving tissue-task performance over the Phase 3 checkpoint.
  - Yes, it preserved perturbation capability at a very high absolute level compared with the frozen Phase 1 model.
- Limitation:
  - No, it did not fully preserve Phase 3 perturbation performance. The retention tables show clear degradation in perturbation error metrics after tissue adaptation.
  - No, it has not yet established strong external generalization because `external_models` is still `null` and no `GSE130756` evaluation was completed.
  - No, it has not yet established strong unseen-patient biological generalization because the current held-out test groups are limited to only three groups and include `MUTZ3` and `OCI-AML3`, which makes the current test set narrower than an ideal pure multi-patient clinical holdout.
- Final judgment:
  - Phase 4 is successful as a proof-of-concept for sequential tissue adaptation.
  - Phase 4 is not yet sufficient as final evidence of robust patient-generalizable and perturbation-stable performance.
  - The current results support moving forward, but they also justify the planned stricter evaluation work in Phase 5.

## Main Risks
- The tissue cohorts are still not training-ready because Phase 2 stopped at metadata-level readiness for dense text matrices.
- Phase 3’s current evaluation results are extremely strong and may overestimate generalization; Phase 4 must not rely on those results alone when judging success.
- Continual fine-tuning on patient tissue may erase perturbation knowledge unless replay or another retention strategy is included.
- Public tissue cohorts may not provide perfectly clean malignant-versus-normal labels, so annotation uncertainty must be handled explicitly.

## Pending Issues
- Full dense-matrix conversion of all intended `GSE116256` samples remains the first execution priority for real Phase 4 work.
- Optional bounded or staged handling of `GSE130756` may still be necessary because the external cohort is much larger than `GSE116256`.
- The exact retention strategy for protecting Phase 3 perturbation performance still needs further improvement because the current Phase 4 checkpoint shows measurable perturbation forgetting.
- The eventual Phase 4 evaluation must be stricter than the current Phase 3 reconstruction-style comparison if it is to support strong biological conclusions.
- The current plotting style uses linear-scale bar plots, so Phase 3 and Phase 4 differences are visually compressed whenever Phase 1 is much worse. Future plots should add log-scale or delta-only comparisons.

## Notes for Execution
- Phase 4 should not start from model coding first.
- The implementation scaffold is now present, so the next manual execution sequence should be:
  - `python ./Phase_4/src/prepare_phase4_tissue_data.py --dataset GSE116256`
  - `python ./Phase_4/src/annotate_phase4_tissue.py --input-h5ad ./Phase_4/artifacts/data/GSE116256_tissue.h5ad --output-h5ad ./Phase_4/artifacts/data/GSE116256_tissue.annotated.h5ad`
  - `python ./Phase_4/src/train_scgpt_tissue.py --test true`
  - `python ./Phase_4/src/train_scgpt_tissue.py`
  - `python ./Phase_4/src/evaluate_scgpt_tissue.py --finetuned-dir ./Phase_4/artifacts/output/<timestamp>/model`
  - `python ./Phase_4/src/plot_phase4_results.py --tissue-metrics-csv ./Phase_4/artifacts/eval/tissue_metrics.csv --patient-metrics-csv ./Phase_4/artifacts/eval/patient_metrics.csv --retention-summary-csv ./Phase_4/artifacts/eval/retention_summary.csv --output-dir ./Phase_4/artifacts/figures`
