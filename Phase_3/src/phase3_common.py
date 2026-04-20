"""Shared utilities for Phase 3 perturbation fine-tuning.

Inputs:
    Configuration paths, checkpoint paths, and Phase 2 dataset artifacts.

Outputs:
    Resolved paths, merged hyperparameter dictionaries, logging helpers, and
    perturbation utility functions reused across Phase 3 scripts.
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
PHASE_ROOT = PROJECT_ROOT / "Phase_3"
DOC_ROOT = PHASE_ROOT / "doc"
SRC_ROOT = PHASE_ROOT / "src"
ARTIFACT_ROOT = PHASE_ROOT / "artifacts"
DATA_ROOT = ARTIFACT_ROOT / "data"
CHECKPOINT_ROOT = ARTIFACT_ROOT / "checkpoints"
EVAL_ROOT = ARTIFACT_ROOT / "eval"
FIGURE_ROOT = ARTIFACT_ROOT / "figures"
OUTPUT_ROOT = ARTIFACT_ROOT / "output"
LOG_PATH = DOC_ROOT / "log.md"
PHASE2_EXTRACTED = PROJECT_ROOT / "Phase_2" / "artifacts" / "extracted" / "GSE200201"
PHASE2_SPLITS = PROJECT_ROOT / "Phase_2" / "artifacts" / "manifests" / "GSE200201_group_splits.csv"
PHASE1_CHECKPOINT = PROJECT_ROOT / "Phase_1" / "artifacts" / "checkpoints" / "blood"
DEFAULT_CONFIG_PATH = SRC_ROOT / "configs" / "phase3_scgpt_perturb.json"


CONTROL_TOKENS = {
    "NTC",
    "CTRL",
    "CONTROL",
    "NON_TARGETING",
    "SAFE",
}

CONTROL_PATTERNS = [
    re.compile(r"^NTC\d*$", re.IGNORECASE),
    re.compile(r"^CTRL\d*$", re.IGNORECASE),
    re.compile(r"^CONTROL\d*$", re.IGNORECASE),
    re.compile(r"^NON[-_ ]?TARGET", re.IGNORECASE),
    re.compile(r"^SAFE", re.IGNORECASE),
]


def ensure_runtime_env() -> None:
    """Redirect cache directories into writable project paths.

    Outputs:
        None. Environment variables are set in-process.
    """
    mpl_dir = ARTIFACT_ROOT / ".mplconfig"
    numba_dir = ARTIFACT_ROOT / ".numba_cache"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    numba_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(numba_dir))


def ensure_phase3_dirs() -> None:
    """Create standard Phase 3 directories.

    Outputs:
        None. Required directories are created if missing.
    """
    for directory in [
        DOC_ROOT,
        DATA_ROOT,
        CHECKPOINT_ROOT,
        EVAL_ROOT,
        FIGURE_ROOT,
        OUTPUT_ROOT,
        SRC_ROOT / "configs",
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def now_string() -> str:
    """Return a timestamp string for logs.

    Returns:
        str: `YYYY-MM-DD hh:mm:ss` timestamp.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_timestamp() -> str:
    """Return a filesystem-friendly timestamp.

    Returns:
        str: Timestamp formatted as `yyyymmdd_hhmmss`.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def append_phase3_log(message: str) -> None:
    """Append a runtime entry to the Phase 3 log.

    Inputs:
        message: Free-text message.

    Outputs:
        None. Appends to `Phase_3/doc/log.md`.
    """
    ensure_phase3_dirs()
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[Tested&Ran on time: {now_string()}]\n")
        handle.write(f"Running Result: {message}\n")


def prepare_output_run_dir(base_output_dir: Path) -> dict[str, Path]:
    """Create a timestamped output run directory structure.

    Inputs:
        base_output_dir: Shared output root used by both test and real training.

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
        config_path: Phase 3 config path.
        test: Whether to use test-mode hyperparameters.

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
    """Load checkpoint vocabulary mapping.

    Inputs:
        vocab_path: Path to `vocab.json`.

    Returns:
        dict[str, int]: Token-to-index mapping.
    """
    return load_json(vocab_path)


def parse_feature_call(feature_call: str) -> tuple[str, str]:
    """Parse a protospacer call into sgRNA and perturbation-gene labels.

    Inputs:
        feature_call: Protospacer call string.

    Returns:
        tuple[str, str]: `(sgRNA_label, perturbation_gene_label)`.
    """
    tokens = [token.strip() for token in str(feature_call).split("|") if token.strip()]
    if not tokens:
        return "control", "control"
    sgrna = "|".join(sorted(tokens))
    genes = []
    for token in tokens:
        gene = token.split("_")[0].upper()
        genes.append(gene)
    perturbation_gene = "|".join(sorted(dict.fromkeys(genes)))
    return sgrna, perturbation_gene


def is_control_perturbation(perturbation_gene: str) -> bool:
    """Check whether a perturbation label should be treated as control.

    Inputs:
        perturbation_gene: Parsed perturbation label.

    Returns:
        bool: Whether the label is a control perturbation.
    """
    tokens = [token.strip().upper() for token in str(perturbation_gene).split("|") if token.strip()]
    if not tokens:
        return False

    def token_is_control(token: str) -> bool:
        if token in CONTROL_TOKENS:
            return True
        return any(pattern.match(token) for pattern in CONTROL_PATTERNS)

    return all(token_is_control(token) for token in tokens)


def build_gene_id_array(gene_names: list[str], vocab: dict[str, int]) -> np.ndarray:
    """Map gene names to scGPT vocabulary IDs.

    Inputs:
        gene_names: Ordered gene-name list.
        vocab: Token-to-index vocabulary mapping.

    Returns:
        np.ndarray: Integer ID array with `-1` for out-of-vocabulary genes.
    """
    return np.asarray([vocab.get(gene, -1) for gene in gene_names], dtype=np.int64)


def choose_selected_genes(adata, max_seq_len: int) -> list[str]:
    """Choose bounded AnnData variable names for training and evaluation.

    Inputs:
        adata: Input AnnData.
        max_seq_len: Maximum number of genes to keep.

    Returns:
        list[str]: Selected unique `adata.var_names` entries.
    """
    if "id_in_vocab" in adata.var.columns:
        valid = adata.var["id_in_vocab"].to_numpy() >= 0
        gene_frame = adata.var.loc[valid].copy()
    else:
        gene_frame = adata.var.copy()
    if gene_frame.empty:
        return []

    var_names = gene_frame.index.astype(str).tolist()
    if len(var_names) <= max_seq_len:
        return var_names

    matrix = adata[:, gene_frame.index].X
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    variances = np.asarray(matrix.var(axis=0)).reshape(-1)
    top_idx = np.argsort(-variances)[:max_seq_len]
    return [var_names[idx] for idx in top_idx]
