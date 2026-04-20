"""Run the full Phase 2 AML dataset acquisition and harmonization workflow.

Inputs:
    None directly. Uses dataset specifications and repository paths declared in
    Phase 2 helper modules.

Outputs:
    Downloaded archives, extracted files, processed datasets, split manifests,
    QC figures, and phase-level logs.
"""

from __future__ import annotations

import argparse

from download_datasets import download_all
from inspect_archives import inspect_all
from make_splits import make_all_splits
from phase2_common import append_log, ensure_phase_directories
from preprocess_datasets import preprocess_all
from visualize_qc import visualize_all


def run_pipeline(force_download: bool = False) -> dict:
    """Execute the full Phase 2 pipeline.

    Inputs:
        force_download: Whether to redownload archives even if present.

    Outputs:
        dict: Pipeline summary by stage.
    """
    ensure_phase_directories()
    append_log("Tested&Ran", "Starting Phase 2 end-to-end pipeline.")
    download_summary = download_all(force=force_download)
    archive_summary = inspect_all(extract=True)
    preprocess_summary = preprocess_all()
    split_summary = make_all_splits()
    visualization_summary = visualize_all()

    summary = {
        "download_summary": download_summary,
        "archive_summary": archive_summary,
        "preprocess_summary": preprocess_summary,
        "split_summary": split_summary,
        "visualization_summary": visualization_summary,
    }
    append_log("Tested&Ran", "Completed Phase 2 end-to-end pipeline.")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Outputs:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Run the full Phase 2 pipeline.")
    parser.add_argument("--force-download", action="store_true", help="Redownload all archives.")
    return parser.parse_args()


def main() -> int:
    """Entry point for Phase 2 orchestration.

    Outputs:
        int: Process exit code.
    """
    args = parse_args()
    run_pipeline(force_download=args.force_download)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
