# Phase 3 Log

[Edited on time: 2026-04-15 23:20:00]
Problem solved: Completed the Phase 3 research, design, and planning documents based on the project blueprint, Phase 1 deployment, Phase 2 data outputs, and the Phase 3-specific local instructions in `doc/Phase_3/AGENTS.md`.
Edited files:
    [Phase_3/doc/plan.md: ADD 177 lines; DELETE 0 lines]
    [Phase_3/doc/report.md: ADD 24 lines; DELETE 0 lines]
    [Phase_3/doc/log.md: ADD 8 lines; DELETE 0 lines]

[Reviewed on time: 2026-04-16 22:40:00]
Follow problem targeted:
  1. User review confirmed `torch_geometric` was manually installed successfully in `AIVC_DIPG`.
  2. Phase 3 plan/report were revised to remove the old `torch_geometric` blocker and allow GEARS-compatible utilities.
  3. Smoke preparation showed no explicit controls in the tiny sample, so the plan now documents a train-mean pseudo-control fallback for delta metrics.

[Edited on time: 2026-04-16 22:45:00]
Problem solved: Added Phase 3 source code scaffolding, external JSON config, compact called-cell data preparation, scGPT perturbation training/evaluation entrypoints, result plotting, and smoke validation.
Edited files:
    [Phase_3/doc/plan.md: ADD 4 lines; DELETE 2 lines]
    [Phase_3/doc/report.md: ADD 3 lines; DELETE 0 lines]
    [Phase_3/src/configs/phase3_scgpt_perturb.json: ADD 47 lines; DELETE 0 lines]
    [Phase_3/src/phase3_common.py: ADD 218 lines; DELETE 0 lines]
    [Phase_3/src/prepare_phase3_perturb_data.py: ADD 281 lines; DELETE 0 lines]
    [Phase_3/src/train_scgpt_perturb.py: ADD 406 lines; DELETE 0 lines]
    [Phase_3/src/evaluate_scgpt_perturb.py: ADD 236 lines; DELETE 0 lines]
    [Phase_3/src/plot_phase3_results.py: ADD 111 lines; DELETE 0 lines]
    [Phase_3/src/run_phase3_smoke.py: ADD 61 lines; DELETE 0 lines]

[Tested&Ran on time: 2026-04-16 22:50:00]
Running Result: Ran Python syntax checks for all Phase 3 scripts and executed `run_phase3_smoke.py`; smoke preparation succeeded with 128 cells, 36,717 genes, 52 perturbation groups, and split counts train=54, validation=14, test=60.

[Edited on time: 2026-04-16 22:58:00]
Problem solved: Updated the Phase 3 report to reflect the reviewed design changes, implemented source files, smoke outputs, and remaining manual-training blockers.
Edited files:
    [Phase_3/doc/report.md: ADD 18 lines; DELETE 3 lines]
    [Phase_3/doc/log.md: ADD 6 lines; DELETE 0 lines]

[Tested&Ran on time: 2026-04-16 00:20:12]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/smoke/phase3_smoke_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 00:20:12]
Running Result: Completed Phase 3 smoke preparation at Phase_3/artifacts/smoke.

[Tested&Ran on time: 2026-04-16 11:47:09]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 23:30:00]
Running Result: Human user ran `python ./Phase_3/src/prepare_phase3_perturb_data.py`. The script emitted a non-fatal warning from `anndata` about non-unique variable names and then failed at the final summary-print step with `NameError: name 'json' is not defined` in `prepare_phase3_perturb_data.py`.

[Edited on time: 2026-04-16 23:31:00]
Problem solved: Fixed the `NameError` in `prepare_phase3_perturb_data.py` by restoring the missing standard-library `json` import and recorded the human-run failure in the Phase 3 log.
Edited files:
    [Phase_3/src/prepare_phase3_perturb_data.py: ADD 1 lines; DELETE 0 lines]
    [Phase_3/doc/log.md: ADD 9 lines; DELETE 0 lines]

[Edited on time: 2026-04-16 23:40:00]
Problem solved: Fixed the duplicate-`var_names` warning root cause by switching Phase 3 compact-data generation to use unique `feature_id` values as `AnnData.var_names`, while keeping `gene_name` as metadata for scGPT vocabulary mapping.
Edited files:
    [Phase_3/src/prepare_phase3_perturb_data.py: ADD 0 lines; DELETE 0 lines]
    [Phase_3/src/phase3_common.py: ADD 0 lines; DELETE 0 lines]
    [Phase_3/src/train_scgpt_perturb.py: ADD 0 lines; DELETE 0 lines]

[Edited on time: 2026-04-16 23:45:00]
Problem solved: Updated the Phase 3 plan/report to reflect the new split-balancing logic, default training-script parameters, timestamped output-folder structure, resume-checkpoint behavior, and the project-root README.
Edited files:
    [Phase_3/doc/plan.md: ADD 26 lines; DELETE 5 lines]
    [Phase_3/doc/report.md: ADD 9 lines; DELETE 0 lines]
    [Phase_3/doc/log.md: ADD 11 lines; DELETE 0 lines]

[Tested&Ran on time: 2026-04-16 16:27:37]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 16:30:41]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 16:35:52]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 17:13:42]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/smoke/phase3_smoke_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 17:13:42]
Running Result: Completed Phase 3 smoke preparation at Phase_3/artifacts/smoke.

[Tested&Ran on time: 2026-04-16 17:17:50]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 17:19:12]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/smoke/phase3_smoke_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 17:19:12]
Running Result: Completed Phase 3 smoke preparation at Phase_3/artifacts/smoke.

[Tested&Ran on time: 2026-04-16 17:27:08]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 17:29:58]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 23:55:00]
Running Result: Human user ran `python ./Phase_3/src/train_scgpt_perturb.py --test true`. The script started correctly, but training failed at the first transformer forward pass with `RuntimeError: cannot reshape tensor of 0 elements ... src_len 0`. Root cause: the compact Phase 3 dataset had `gene_name = NaN` for all variables, which made `id_in_vocab` equal to `-1` for every gene and caused the selected training gene set to collapse to length zero.

[Edited on time: 2026-04-16 23:57:00]
Problem solved: Fixed the Phase 3 training crash by correcting `prepare_phase3_perturb_data.py` so `var` metadata is built positionally from the gene table, preserving `gene_name` values, and by using unique `feature_id` values as `AnnData.var_names`. Added an explicit guard in `train_scgpt_perturb.py` to fail early with a clear message if no genes match the checkpoint vocabulary. Verified the repaired dataset now contains `24,288` mapped genes and the test-mode training input tensors have shape train `(512, 1024)`, validation `(256, 1024)`, test `(256, 1024)`.
Edited files:
    [Phase_3/src/prepare_phase3_perturb_data.py: ADD 5 lines; DELETE 2 lines]
    [Phase_3/src/train_scgpt_perturb.py: ADD 5 lines; DELETE 0 lines]
    [Phase_3/doc/log.md: ADD 9 lines; DELETE 0 lines]

[Tested&Ran on time: 2026-04-17 00:10:00]
Running Result: Inspected raw `GSE200201` protospacer calls directly and confirmed that the dataset does contain control-like guides. The earlier `n_controls = 0` issue was caused by narrow control-token parsing rather than absence of controls in the source data. After expanding control recognition to include `NTC1`, `NTC5`, `NTC6`, and `NTC7` style labels, regenerating `Phase_3/artifacts/data/GSE200201_called_cells.h5ad` produced `n_controls = 1377`.

[Tested&Ran on time: 2026-04-16 17:34:12]
Running Result: Phase 3 training scaffold finished a manual-run-ready training cycle in output dir Phase_3/artifacts/output/20260416_173352.

[Edited on time: 2026-04-16 23:59:00]
Problem solved: Added automatic Phase 3 training-curve plotting. `train_scgpt_perturb.py` now calls `plot_epoch_metrics` after writing `epoch_metrics.csv`, and the figures are saved directly in each run's `result` directory. The plotting script also supports manual training-curve generation through `--epoch-metrics-csv`.
Edited files:
    [Phase_3/src/plot_phase3_results.py: ADD 52 lines; DELETE 6 lines]
    [Phase_3/src/train_scgpt_perturb.py: ADD 5 lines; DELETE 1 lines]
    [Phase_3/doc/report.md: ADD 6 lines; DELETE 0 lines]
    [Phase_3/doc/log.md: ADD 8 lines; DELETE 0 lines]
    [README.md: ADD 8 lines; DELETE 0 lines]

[Tested&Ran on time: 2026-04-17 00:02:00]
Running Result: Validated `plot_epoch_metrics` using a temporary `epoch_metrics.csv`; generated `training_metrics_over_epochs.png`, `train_mse_over_epochs.png`, `val_mse_over_epochs.png`, and `val_mae_over_epochs.png` successfully.

[Tested&Ran on time: 2026-04-16 17:44:45]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 17:45:08]
Running Result: Phase 3 training scaffold finished a manual-run-ready training cycle in output dir Phase_3/artifacts/output/20260416_174447.

[Tested&Ran on time: 2026-04-16 17:50:15]
Running Result: Phase 3 training scaffold finished a manual-run-ready training cycle in output dir Phase_3/artifacts/output/20260416_174926.

[Tested&Ran on time: 2026-04-16 19:27:16]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/data/GSE200201_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 19:49:31]
Running Result: Prepared compact perturbation dataset at Phase_3/artifacts/smoke/phase3_smoke_called_cells.h5ad.

[Tested&Ran on time: 2026-04-16 19:49:31]
Running Result: Completed Phase 3 smoke preparation at Phase_3/artifacts/smoke.

[Tested&Ran on time: 2026-04-16 20:23:15]
Running Result: Phase 3 training scaffold finished a manual-run-ready training cycle in output dir Phase_3/artifacts/output/20260416_195246.

[Tested&Ran on time: 2026-04-16 20:43:56]
Running Result: Human user reported that `python ./Phase_3/src/train_scgpt_perturb.py` appeared to stop early after epoch 6 during the run at `Phase_3/artifacts/output/20260416_195246`. Inspection of `resolved_config.json`, `training_summary.json`, and `epoch_metrics.csv` confirmed that the run ended by design through early stopping, not by crash. The config requested `epochs = 200` but also set `early_stopping_patience = 3`; validation MSE improved through epoch 3 and then worsened for epochs 4, 5, and 6, so the script exited after 3 consecutive non-improving validation epochs.

[Edited on time: 2026-04-16 20:43:56]
Problem solved: Improved Phase 3 training observability so early stopping is explicit in console output and in the saved training summary. The trainer now prints resolved training controls, per-epoch metric summaries, best-model updates, checkpoint-save events, early-stopping trigger messages, and final completed/requested epoch counts. It also writes `epochs_requested`, `epochs_completed`, `early_stopping_patience`, `early_stopped`, and `early_stop_reason` into `training_summary.json`.
Edited files:
    [Phase_3/src/train_scgpt_perturb.py: ADD 28 lines; DELETE 2 lines]
    [Phase_3/doc/log.md: ADD 9 lines; DELETE 0 lines]

[Tested&Ran on time: 2026-04-17 09:03:17]
Running Result: Phase 3 training scaffold finished a manual-run-ready training cycle in output dir Phase_3/artifacts/output/20260416_204941.

[Reviewed on time: 2026-04-17 11:58:23]
Follow problem targeted:
  1. Reviewed `Phase_3/artifacts/eval/metrics.csv`, `Phase_3/artifacts/eval/metrics.json`, and `Phase_3/artifacts/eval/perturbation_metrics.csv`.
  2. Reviewed available evaluation figures under `Phase_3/artifacts/figures/eval`.
  3. Interpreted the frozen pretrained versus fine-tuned comparison and clarified the meaning of `pearson_delta_vs_ctrl`.
  4. Identified that the fine-tuned model strongly outperforms the frozen baseline under the current reconstruction-style evaluation, but the near-perfect results require stricter counterfactual or unseen-perturbation checks before biological interpretation.

[Edited on time: 2026-04-17 11:58:23]
Problem solved: Added the Phase 3 frozen-versus-fine-tuned model comparison, metric interpretation, figure paths, and evaluation caveats to the Phase 3 report.
Edited files:
    [Phase_3/doc/report.md: ADD 43 lines; DELETE 6 lines]
    [Phase_3/doc/log.md: ADD 12 lines; DELETE 0 lines]
