"""Run a short Phase 4 smoke validation.

Inputs:
    - Phase 4 config JSON.

Outputs:
    - Small smoke preparation outputs.
    - Optional short test-mode training outputs.
    - Smoke summary JSON.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

from phase4_common import ensure_runtime_env

ensure_runtime_env()

from annotate_phase4_tissue import annotate_dataset
from phase4_common import DEFAULT_CONFIG_PATH, SMOKE_ROOT, append_phase4_log, ensure_phase4_dirs, write_json
from prepare_phase4_tissue_data import prepare_all
from train_scgpt_tissue import train_model


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Run a short Phase 4 smoke validation.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 4 config JSON path.")
    return parser.parse_args()


def main() -> int:
    """Entry point for Phase 4 smoke validation.

    Returns:
        int: Process exit code.
    """
    ensure_phase4_dirs()
    smoke_data = SMOKE_ROOT / "GSE116256_tissue_smoke.h5ad"
    smoke_annotated = SMOKE_ROOT / "GSE116256_tissue_smoke.annotated.h5ad"
    smoke_output = SMOKE_ROOT / "output"

    print("[Phase 4] Starting smoke validation.")
    prep_args = SimpleNamespace(
        config=str(Path(args.config)),
        dataset="GSE116256",
        test="true",
        max_samples=2,
        max_cells_per_sample=128,
        gse116256_output=str(smoke_data),
        gse130756_output=str(SMOKE_ROOT / "unused_external_smoke.h5ad"),
    )
    prep_summary = prepare_all(prep_args)
    annotation_summary = annotate_dataset(smoke_data, smoke_annotated)

    train_args = SimpleNamespace(
        config=str(Path(args.config)),
        pretrained_checkpoint_dir=None,
        phase3_checkpoint=None,
        input_h5ad=str(smoke_annotated),
        replay_input_h5ad=None,
        output_dir=str(smoke_output),
        resume_checkpoint=None,
        test="true",
    )
    training_summary = train_model(train_args)

    summary = {
        "prep_summary": prep_summary,
        "annotation_summary": annotation_summary,
        "training_summary": training_summary,
        "smoke_data": str(smoke_data),
        "smoke_annotated": str(smoke_annotated),
        "smoke_output": str(smoke_output),
    }
    write_json(SMOKE_ROOT / "smoke_summary.json", summary)
    append_phase4_log(f"Completed Phase 4 smoke validation at {SMOKE_ROOT}.")
    print("[Phase 4] Smoke validation finished.")
    return 0


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(main())


# File summary:
# - Runs a bounded Phase 4 data-preparation, annotation, and short test-mode training pass.
# - Intended for quick wiring validation, not for real tissue training.
