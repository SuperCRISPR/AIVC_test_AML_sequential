"""Run the full Phase 5 evaluation and interpretation workflow.

Inputs:
    - Phase 5 config JSON.

Outputs:
    - Artifact manifest
    - Cross-stage tissue metrics
    - Perturbation-retention metrics
    - Heterogeneity analysis tables
    - Clustering tables
    - Final figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cluster_response_patterns import cluster_patterns
from discover_phase5_inputs import discover_inputs
from evaluate_cross_stage_models import evaluate_cross_stage
from evaluate_perturbation_retention import evaluate_retention
from analyze_response_heterogeneity import analyze_heterogeneity
from plot_phase5_results import plot_phase5
from phase5_common import DEFAULT_CONFIG_PATH, REPORT_ROOT, append_phase5_log, ensure_phase5_dirs, write_json


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Run the full Phase 5 evaluation workflow.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode overrides.")
    return parser.parse_args()


def run_phase5(config_path: Path, test: bool) -> dict:
    """Run the complete Phase 5 workflow.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode overrides.

    Returns:
        dict: Phase 5 execution summary.
    """
    ensure_phase5_dirs()
    print(f"[Phase 5] Starting full evaluation workflow. test_mode={test}")
    manifest = discover_inputs(config_path, test=test)
    tissue_summary = evaluate_cross_stage(config_path, test=test)
    retention_summary = evaluate_retention(config_path, test=test)
    heterogeneity_summary = analyze_heterogeneity(config_path, test=test)
    cluster_summary = cluster_patterns(config_path, test=test)
    figures = plot_phase5(config_path, test=test)
    summary = {
        "artifact_manifest": manifest,
        "tissue_summary": tissue_summary,
        "retention_summary": retention_summary,
        "heterogeneity_summary": heterogeneity_summary,
        "cluster_summary": cluster_summary,
        "figures": [str(path) for path in figures],
    }
    write_json(REPORT_ROOT / "phase5_summary.json", summary)
    append_phase5_log("Completed the full Phase 5 evaluation workflow.")
    print(f"[Phase 5] Completed full evaluation workflow. Generated {len(figures)} figures.")
    return summary


def main() -> int:
    """Entry point for Phase 5.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    run_phase5(Path(args.config), test=args.test == "true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Orchestrates the entire Phase 5 evaluation and interpretation workflow.
# - Runs artifact discovery, metrics, heterogeneity analysis, clustering, and plotting in serial order.
