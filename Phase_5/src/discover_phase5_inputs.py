"""Discover and validate Phase 5 input artifacts.

Inputs:
    - Phase 5 config JSON.

Outputs:
    - Artifact manifest JSON under `Phase_5/artifacts/reports/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phase5_common import DEFAULT_CONFIG_PATH, REPORT_ROOT, append_phase5_log, ensure_phase5_dirs, resolve_mode_config, write_json


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Discover Phase 5 input artifacts.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode config.")
    return parser.parse_args()


def discover_inputs(config_path: Path, test: bool) -> dict:
    """Discover required Phase 5 inputs.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode config.

    Returns:
        dict: Artifact manifest.
    """
    ensure_phase5_dirs()
    resolved = resolve_mode_config(config_path, test=test)
    paths = {
        "pretrained_checkpoint_dir": resolved["pretrained_checkpoint_dir"],
        "phase3_checkpoint": resolved["phase3_checkpoint"],
        "phase3_config_path": resolved["phase3_config_path"],
        "phase3_data_h5ad": resolved["phase3_data_h5ad"],
        "phase3_eval_dir": resolved["phase3_eval_dir"],
        "phase4_checkpoint": resolved["phase4_checkpoint"],
        "phase4_tissue_h5ad": resolved["phase4_tissue_h5ad"],
        "phase4_external_h5ad": resolved["phase4_external_h5ad"],
        "phase4_selected_genes_json": resolved["phase4_selected_genes_json"],
        "phase4_eval_dir": resolved["phase4_eval_dir"],
    }
    manifest = {
        "config_path": str(config_path),
        "test_mode": bool(test),
        "paths": {key: {"path": value, "exists": Path(value).exists()} for key, value in paths.items()},
    }
    return manifest


def main() -> int:
    """Entry point for artifact discovery.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    manifest = discover_inputs(Path(args.config), test=args.test == "true")
    output_path = REPORT_ROOT / "artifact_manifest.json"
    write_json(output_path, manifest)
    append_phase5_log(f"Discovered Phase 5 input artifacts under {output_path}.")
    print(f"[Phase 5] Wrote artifact manifest to {output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Validates the expected Phase 1-4 input paths for Phase 5.
# - Writes a machine-readable manifest for later evaluation scripts.
