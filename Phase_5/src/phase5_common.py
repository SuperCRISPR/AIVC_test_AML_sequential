"""Shared utilities for Phase 5 evaluation and interpretation.

Inputs:
    Configuration paths, model checkpoints, and Phase 3/4 evaluation artifacts.

Outputs:
    Directory helpers, JSON/CSV helpers, logging helpers, and lightweight
    model/data utilities reused across Phase 5 scripts.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE_ROOT = PROJECT_ROOT / "Phase_5"
DOC_ROOT = PHASE_ROOT / "doc"
SRC_ROOT = PHASE_ROOT / "src"
ARTIFACT_ROOT = PHASE_ROOT / "artifacts"
PREDICTION_ROOT = ARTIFACT_ROOT / "predictions"
METRIC_ROOT = ARTIFACT_ROOT / "metrics"
TABLE_ROOT = ARTIFACT_ROOT / "tables"
FIGURE_ROOT = ARTIFACT_ROOT / "figures"
REPORT_ROOT = ARTIFACT_ROOT / "reports"
LOG_PATH = DOC_ROOT / "log.md"
DEFAULT_CONFIG_PATH = SRC_ROOT / "configs" / "phase5_evaluation.json"


def ensure_runtime_env() -> None:
    """Redirect cache directories into writable Phase 5 artifact paths.

    Outputs:
        None. Environment variables are set in-process.
    """
    mpl_dir = ARTIFACT_ROOT / ".mplconfig"
    numba_dir = ARTIFACT_ROOT / ".numba_cache"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    numba_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_dir))


def ensure_phase5_dirs() -> None:
    """Create the standard Phase 5 directory structure.

    Outputs:
        None. Required directories are created if missing.
    """
    for directory in [
        DOC_ROOT,
        SRC_ROOT,
        SRC_ROOT / "configs",
        ARTIFACT_ROOT,
        PREDICTION_ROOT,
        METRIC_ROOT,
        TABLE_ROOT,
        FIGURE_ROOT,
        REPORT_ROOT,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def now_string() -> str:
    """Return a human-readable timestamp string.

    Returns:
        str: Timestamp formatted as `YYYY-MM-DD hh:mm:ss`.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_phase5_log(message: str) -> None:
    """Append a runtime entry to the Phase 5 log.

    Inputs:
        message: Free-text runtime message.

    Outputs:
        None. Appends to `Phase_5/doc/log.md`.
    """
    ensure_phase5_dirs()
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[Tested&Ran on time: {now_string()}]\n")
        handle.write(f"Running Result: {message}\n")


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file.

    Inputs:
        path: JSON path.

    Returns:
        dict[str, Any]: Parsed JSON object.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    """Write a JSON payload with indentation.

    Inputs:
        path: Output path.
        payload: JSON-serializable payload.

    Outputs:
        None. Writes the JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def resolve_mode_config(config_path: Path, test: bool) -> dict[str, Any]:
    """Resolve common plus mode-specific configuration.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode overrides.

    Returns:
        dict[str, Any]: Resolved config dictionary.
    """
    config = load_json(config_path)
    resolved = dict(config.get("common", {}))
    resolved.update(config["test_mode" if test else "real_mode"])
    resolved["test"] = bool(test)
    resolved["config_path"] = str(config_path)
    return resolved


def load_checkpoint_vocab(vocab_path: Path) -> dict[str, int]:
    """Load a scGPT vocabulary mapping.

    Inputs:
        vocab_path: Path to `vocab.json`.

    Returns:
        dict[str, int]: Token-to-index mapping.
    """
    return load_json(vocab_path)


def build_gene_id_array(gene_names: list[str], vocab: dict[str, int]) -> np.ndarray:
    """Map gene names to scGPT vocabulary IDs.

    Inputs:
        gene_names: Ordered gene-name list.
        vocab: Token-to-index mapping.

    Returns:
        np.ndarray: Integer ID array with `-1` for out-of-vocabulary genes.
    """
    return np.asarray([vocab.get(gene, -1) for gene in gene_names], dtype=np.int64)


def load_phase4_selected_gene_names(path: Path) -> list[str]:
    """Load the selected Phase 4 gene-name list.

    Inputs:
        path: JSON path written by Phase 4 training.

    Returns:
        list[str]: Ordered selected gene names.
    """
    payload = load_json(path)
    if "selected_gene_names" in payload:
        return [str(item) for item in payload["selected_gene_names"]]
    key = next(iter(payload))
    return [str(item) for item in payload[key]]


def infer_analysis_state(cell_label: str, malignancy_label: str) -> str:
    """Infer a coarse analysis state for Phase 5 heterogeneity analysis.

    Inputs:
        cell_label: Raw cell-state label.
        malignancy_label: Raw malignancy label.

    Returns:
        str: Coarse analysis state.
    """
    cell_token = str(cell_label).lower()
    malignancy_token = str(malignancy_label).lower()
    if malignancy_token == "normal":
        return "normal_like"
    if "prog" in cell_token:
        return "proliferative_like"
    if malignancy_token == "malignant":
        return "malignant_other"
    return "unknown"


def set_random_seed(seed: int) -> None:
    """Set deterministic NumPy and Python seeds.

    Inputs:
        seed: Integer seed.

    Outputs:
        None. Updates process-level random seeds.
    """
    random.seed(seed)
    np.random.seed(seed)


# File summary:
# - Defines shared Phase 5 paths, logging helpers, config resolution,
#   vocabulary helpers, and coarse state-label utilities.
# - This module is the common dependency used by all Phase 5 scripts.
