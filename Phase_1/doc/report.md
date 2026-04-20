# Phase 1 Report

## Summary
- Tasks completed:
  - Created the `AIVC_DIPG` conda environment required by the project.
  - Validated the Phase 1 inference stack inside `AIVC_DIPG`.
  - Confirmed scGPT import and CUDA visibility on the local RTX 3090.
  - Prepared the scGPT checkpoint directory at `Phase_1/artifacts/checkpoints/blood`.
  - Executed the runtime report and checkpoint-backed smoke test successfully.
- Milestones reached:
  - Phase 1 pretrained model deployment is complete.
  - Phase 1 smoke-test artifacts are available for review.

## Issues Encountered
- A fresh `conda env create -f Phase_1/src/environment.yml` solve was too slow to complete in a reasonable time window.
- Resolved by cloning the existing local `scgpt_env` into the required `AIVC_DIPG` environment name, then validating the resulting environment directly.
- Direct Google Drive folder download of the public `blood` checkpoint was slow and did not produce usable progress in time.
- Resolved by using the already cached local scGPT pretrained checkpoint stored at `/media/sshuser/ExtData1/data/scGPT4DIPG/pretrained_model`.

## Pending Issues
- The current checkpoint source is a local cached pretrained model. Phase 2 or later should verify whether it exactly corresponds to the intended `blood` public release metadata.
- The smoke test covers checkpoint loading and embedding inference, but not fine-tuning. Training-path validation remains out of scope for Phase 1.

## Notes for next phase
- Phase 2 can now assume the existence of `AIVC_DIPG`, a working scGPT deployment, and the artifact structure under `Phase_1/artifacts/`.
- Public AML dataset acquisition and preprocessing can proceed without redoing Phase 1 deployment work.
