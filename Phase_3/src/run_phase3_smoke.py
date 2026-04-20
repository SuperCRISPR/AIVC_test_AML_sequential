"""Run a lightweight Phase 3 smoke check without long training.

Inputs:
    - Phase 3 config.
    - Phase 1 checkpoint directory.
    - Phase 2 extracted perturbation files.

Outputs:
    - Smoke summary JSON.
    - Optional tiny prepared h5ad for validation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phase3_common import DEFAULT_CONFIG_PATH, append_phase3_log, ensure_phase3_dirs, write_json
from prepare_phase3_perturb_data import prepare_dataset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Run a lightweight Phase 3 smoke check.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 3 config JSON.")
    parser.add_argument("--output-dir", default="Phase_3/artifacts/smoke", help="Smoke output directory.")
    return parser.parse_args()


def main() -> int:
    """Execute the Phase 3 smoke check.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    ensure_phase3_dirs()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_h5ad = output_dir / "phase3_smoke_called_cells.h5ad"

    summary = prepare_dataset(
        config_path=Path(args.config),
        test=True,
        output_h5ad=output_h5ad,
        max_samples=1,
        max_cells_per_sample=128,
    )
    write_json(output_dir / "smoke_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    append_phase3_log(f"Completed Phase 3 smoke preparation at {output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
