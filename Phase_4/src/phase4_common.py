"""Shared utilities for Phase 4 patient-tissue adaptation.

Inputs:
    Configuration paths, checkpoint paths, and tissue-cohort artifact paths.

Outputs:
    Resolved directories, JSON helpers, logging helpers, and data/model utility
    functions reused across Phase 4 scripts.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE_ROOT = PROJECT_ROOT / "Phase_4"
DOC_ROOT = PHASE_ROOT / "doc"
SRC_ROOT = PHASE_ROOT / "src"
ARTIFACT_ROOT = PHASE_ROOT / "artifacts"
DATA_ROOT = ARTIFACT_ROOT / "data"
EVAL_ROOT = ARTIFACT_ROOT / "eval"
FIGURE_ROOT = ARTIFACT_ROOT / "figures"
OUTPUT_ROOT = ARTIFACT_ROOT / "output"
SMOKE_ROOT = ARTIFACT_ROOT / "smoke"
LOG_PATH = DOC_ROOT / "log.md"

PHASE1_CHECKPOINT = PROJECT_ROOT / "Phase_1" / "artifacts" / "checkpoints" / "blood"
PHASE2_MANIFESTS = PROJECT_ROOT / "Phase_2" / "artifacts" / "manifests"
PHASE2_TABLES = PROJECT_ROOT / "Phase_2" / "artifacts" / "tables"
PHASE3_DATA = PROJECT_ROOT / "Phase_3" / "artifacts" / "data" / "GSE200201_called_cells.h5ad"
PHASE3_OUTPUT_ROOT = PROJECT_ROOT / "Phase_3" / "artifacts" / "output"
PHASE3_CONFIG = PROJECT_ROOT / "Phase_3" / "src" / "configs" / "phase3_scgpt_perturb.json"
DEFAULT_CONFIG_PATH = SRC_ROOT / "configs" / "phase4_scgpt_tissue.json"


def ensure_runtime_env() -> None:
    """Redirect cache directories into writable Phase 4 artifact paths.

    Outputs:
        None. Environment variables are set in-process.
    """
    mpl_dir = ARTIFACT_ROOT / ".mplconfig"
    numba_dir = ARTIFACT_ROOT / ".numba_cache"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    numba_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_dir))


def ensure_phase4_dirs() -> None:
    """Create standard Phase 4 directory structure.

    Outputs:
        None. Required directories are created if missing.
    """
    for directory in [
        DOC_ROOT,
        SRC_ROOT,
        SRC_ROOT / "configs",
        ARTIFACT_ROOT,
        DATA_ROOT,
        EVAL_ROOT,
        FIGURE_ROOT,
        OUTPUT_ROOT,
        SMOKE_ROOT,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def now_string() -> str:
    """Return a human-readable timestamp string.

    Returns:
        str: Timestamp formatted as `YYYY-MM-DD hh:mm:ss`.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_timestamp() -> str:
    """Return a filesystem-safe timestamp string.

    Returns:
        str: Timestamp formatted as `yyyymmdd_hhmmss`.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def append_phase4_log(message: str) -> None:
    """Append a runtime log entry to the Phase 4 log.

    Inputs:
        message: Free-text runtime message.

    Outputs:
        None. Appends to `Phase_4/doc/log.md`.
    """
    ensure_phase4_dirs()
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[Tested&Ran on time: {now_string()}]\n")
        handle.write(f"Running Result: {message}\n")


def prepare_output_run_dir(base_output_dir: Path) -> dict[str, Path]:
    """Create a timestamped run directory under a shared output root.

    Inputs:
        base_output_dir: Shared output root.

    Returns:
        dict[str, Path]: Directory map with `run_dir`, `result_dir`,
        `model_dir`, and `checkpoint_dir`.
    """
    base_output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = base_output_dir / run_timestamp()
    result_dir = run_dir / "result"
    model_dir = run_dir / "model"
    checkpoint_dir = model_dir / "checkpoint"
    for directory in (run_dir, result_dir, model_dir, checkpoint_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": run_dir,
        "result_dir": result_dir,
        "model_dir": model_dir,
        "checkpoint_dir": checkpoint_dir,
    }


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk.

    Inputs:
        path: JSON file path.

    Returns:
        dict[str, Any]: Parsed JSON object.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    """Write an indented JSON payload.

    Inputs:
        path: Output JSON path.
        payload: JSON-serializable payload.

    Outputs:
        None. Writes the JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def resolve_mode_config(config_path: Path, test: bool) -> dict[str, Any]:
    """Resolve common plus mode-specific configuration.

    Inputs:
        config_path: Phase 4 config file path.
        test: Whether to use test-mode values.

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
    """Load the scGPT vocabulary mapping.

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
        vocab: Token-to-index vocabulary mapping.

    Returns:
        np.ndarray: Integer ID array with `-1` for out-of-vocabulary genes.
    """
    return np.asarray([vocab.get(gene, -1) for gene in gene_names], dtype=np.int64)


def unique_feature_ids(gene_names: list[str]) -> list[str]:
    """Build stable unique feature IDs from a gene-name list.

    Inputs:
        gene_names: Raw gene-name list, possibly with duplicates.

    Returns:
        list[str]: Unique feature IDs preserving original order.
    """
    counts: dict[str, int] = {}
    feature_ids = []
    for gene_name in gene_names:
        count = counts.get(gene_name, 0)
        feature_ids.append(gene_name if count == 0 else f"{gene_name}__dup{count}")
        counts[gene_name] = count + 1
    return feature_ids


def strip_feature_dup_suffix(feature_id: str) -> str:
    """Recover the base gene name from a generated feature ID.

    Inputs:
        feature_id: Feature identifier possibly ending with `__dupN`.

    Returns:
        str: Base gene name.
    """
    return re.sub(r"__dup\d+$", "", str(feature_id))


def choose_selected_gene_names(adata, max_seq_len: int) -> list[str]:
    """Choose unique in-vocabulary gene names for training and evaluation.

    Inputs:
        adata: Input AnnData.
        max_seq_len: Maximum number of genes to keep.

    Returns:
        list[str]: Selected unique gene-name list.
    """
    gene_names = adata.var.get("gene_name", adata.var_names).astype(str)
    valid_mask = adata.var["id_in_vocab"].to_numpy() >= 0 if "id_in_vocab" in adata.var.columns else np.ones(adata.n_vars, dtype=bool)
    candidate_names = []
    candidate_indices = []
    seen = set()
    for index, (gene_name, is_valid) in enumerate(zip(gene_names.tolist(), valid_mask.tolist())):
        if not is_valid or gene_name in seen:
            continue
        seen.add(gene_name)
        candidate_names.append(gene_name)
        candidate_indices.append(index)
    if len(candidate_names) <= max_seq_len:
        return candidate_names
    matrix = adata.X
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=np.float32)
    variances = np.var(matrix[:, candidate_indices], axis=0)
    top_idx = np.argsort(-variances)[:max_seq_len]
    return [candidate_names[idx] for idx in top_idx]


def find_latest_phase3_checkpoint() -> Path | None:
    """Find the latest available Phase 3 `best_model.pt`.

    Returns:
        Path | None: Latest checkpoint path or `None` if unavailable.
    """
    candidates = sorted(PHASE3_OUTPUT_ROOT.glob("*/model/best_model.pt"))
    return candidates[-1] if candidates else None


def resolve_phase3_checkpoint(override: str | None, resolved: dict[str, Any]) -> Path | None:
    """Resolve the Phase 3 initialization checkpoint.

    Inputs:
        override: Optional CLI override.
        resolved: Resolved Phase 4 config.

    Returns:
        Path | None: Checkpoint path or `None` if disabled.
    """
    raw_value = override if override is not None else resolved.get("phase3_checkpoint")
    if raw_value in (None, "", "null", "None"):
        return find_latest_phase3_checkpoint()
    return Path(raw_value)


def infer_tissue_condition(sample_id: str) -> str:
    """Infer a coarse tissue-condition label from a sample identifier.

    Inputs:
        sample_id: Sample identifier.

    Returns:
        str: Coarse condition label.
    """
    token = str(sample_id).upper()
    if "-POST" in token:
        return "post_treatment"
    if "-D0" in token:
        return "baseline"
    if re.search(r"-D\d+$", token):
        return "followup"
    if token.startswith("N"):
        return "normal_reference"
    return "untreated"


def infer_external_malignancy_label(sample_id: str) -> str:
    """Infer a coarse malignancy label for external AML samples.

    Inputs:
        sample_id: Sample identifier.

    Returns:
        str: `malignant`, `normal`, or `unknown`.
    """
    token = str(sample_id).upper()
    if token.startswith("N"):
        return "normal"
    if token.startswith("P"):
        return "malignant"
    return "unknown"


def merge_split_manifest(sample_manifest_path: Path, split_manifest_path: Path | None) -> Any:
    """Merge Phase 2 sample and split manifests.

    Inputs:
        sample_manifest_path: Base sample manifest.
        split_manifest_path: Optional split manifest with `split`.

    Returns:
        Any: Merged pandas DataFrame.
    """
    import pandas as pd

    sample_manifest = pd.read_csv(sample_manifest_path)
    if split_manifest_path is None or not split_manifest_path.exists():
        return sample_manifest
    split_manifest = pd.read_csv(split_manifest_path)
    left_key = "sample_id" if "sample_id" in sample_manifest.columns else "sample_name"
    right_key = "sample_id" if "sample_id" in split_manifest.columns else "sample_name"
    merged = sample_manifest.merge(split_manifest[[right_key, "split"]], left_on=left_key, right_on=right_key, how="left")
    if right_key != left_key and right_key in merged.columns:
        merged = merged.drop(columns=[right_key])
    return merged


# File summary:
# - Defines shared Phase 4 paths, JSON helpers, logging helpers, and
#   lightweight data/model utility functions.
# - This module is the common dependency used by all Phase 4 scripts.
