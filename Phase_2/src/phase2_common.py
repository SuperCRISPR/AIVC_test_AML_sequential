"""Shared helpers for the Phase 2 AML dataset pipeline.

Inputs:
    None directly. Constants in this module define dataset URLs, expected sizes,
    and repository-relative artifact locations.

Outputs:
    Reusable path helpers, manifest utilities, dataset specifications, schema
    normalization helpers, and phase-level logging helpers.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE_ROOT = PROJECT_ROOT / "Phase_2"
DOC_ROOT = PHASE_ROOT / "doc"
ARTIFACT_ROOT = PHASE_ROOT / "artifacts"
RAW_ROOT = ARTIFACT_ROOT / "raw"
EXTRACTED_ROOT = ARTIFACT_ROOT / "extracted"
PROCESSED_ROOT = ARTIFACT_ROOT / "processed"
MANIFEST_ROOT = ARTIFACT_ROOT / "manifests"
FIGURE_ROOT = ARTIFACT_ROOT / "figures"
TABLE_ROOT = ARTIFACT_ROOT / "tables"
LOG_PATH = DOC_ROOT / "log.md"
REPORT_PATH = DOC_ROOT / "report.md"
SCGPT_VOCAB_PATH = PROJECT_ROOT / "Phase_1" / "artifacts" / "checkpoints" / "blood" / "vocab.json"

REQUIRED_OBS_COLUMNS = [
    "dataset_id",
    "source_type",
    "sample_id",
    "patient_id",
    "cell_line_id",
    "condition",
    "perturbation_gene",
    "sgRNA",
    "cell_label",
    "split",
]

REQUIRED_VAR_COLUMNS = [
    "gene_name",
    "feature_id",
]


@dataclass(frozen=True)
class DatasetSpec:
    """Dataset-specific configuration.

    Inputs:
        dataset_id: GEO series accession.
        url: Direct FTP archive URL.
        expected_bytes: Expected archive size in bytes.
        source_type: Standardized dataset type label.
        split_strategy: Name of the splitting strategy.
        external_validation: Whether the dataset is external-only.

    Outputs:
        Immutable dataset configuration object.
    """

    dataset_id: str
    url: str
    expected_bytes: int
    source_type: str
    split_strategy: str
    external_validation: bool = False

    @property
    def archive_name(self) -> str:
        """Return the expected archive name.

        Returns:
            str: Archive filename.
        """
        return f"{self.dataset_id}_RAW.tar"

    @property
    def archive_path(self) -> Path:
        """Return the target archive path.

        Returns:
            Path: Location of the raw archive.
        """
        return RAW_ROOT / self.archive_name

    @property
    def extracted_dir(self) -> Path:
        """Return the extraction directory.

        Returns:
            Path: Extraction directory.
        """
        return EXTRACTED_ROOT / self.dataset_id

    @property
    def processed_path(self) -> Path:
        """Return the processed h5ad path.

        Returns:
            Path: Harmonized output path.
        """
        return PROCESSED_ROOT / f"{self.dataset_id}.h5ad"


DATASET_SPECS = [
    DatasetSpec(
        dataset_id="GSE200201",
        url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE200nnn/GSE200201/suppl/GSE200201_RAW.tar",
        expected_bytes=1325127680,
        source_type="perturb_seq",
        split_strategy="perturbation",
    ),
    DatasetSpec(
        dataset_id="GSE116256",
        url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116256/suppl/GSE116256_RAW.tar",
        expected_bytes=73246720,
        source_type="patient_tissue",
        split_strategy="patient",
    ),
    DatasetSpec(
        dataset_id="GSE130756",
        url="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE130nnn/GSE130756/suppl/GSE130756_RAW.tar",
        expected_bytes=295976960,
        source_type="patient_tissue",
        split_strategy="external_validation",
        external_validation=True,
    ),
]


def ensure_phase_directories() -> None:
    """Create all required Phase 2 directories.

    Outputs:
        None. Ensures the standard directory tree exists.
    """
    for directory in [
        DOC_ROOT,
        RAW_ROOT,
        EXTRACTED_ROOT,
        PROCESSED_ROOT,
        MANIFEST_ROOT,
        FIGURE_ROOT,
        TABLE_ROOT,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def current_timestamp() -> str:
    """Return a timestamp string for logs.

    Returns:
        str: Timestamp formatted as `YYYY-MM-DD hh:mm:ss`.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_log(section_header: str, message: str) -> None:
    """Append a log entry to the Phase 2 log file.

    Inputs:
        section_header: Leading header such as `Tested&Ran` or `Reviewed`.
        message: Free-text execution or review message.

    Outputs:
        None. Appends to `Phase_2/doc/log.md`.
    """
    ensure_phase_directories()
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[{section_header} on time: {current_timestamp()}]\n")
        handle.write(f"Running Result: {message}\n")


def write_json(path: Path, payload: object) -> None:
    """Write JSON payload to disk.

    Inputs:
        path: Output file path.
        payload: JSON-serializable object.

    Outputs:
        None. Writes the JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    """Write a list of dictionaries to CSV.

    Inputs:
        path: Output CSV path.
        rows: Iterable of row dictionaries.

    Outputs:
        None. Writes the CSV file if rows are available.
    """
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def sha256sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the sha256 checksum for a file.

    Inputs:
        path: File path.
        chunk_size: Streaming chunk size in bytes.

    Outputs:
        str: Hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_scgpt_vocab() -> set[str]:
    """Load the Phase 1 scGPT vocabulary.

    Returns:
        set[str]: Vocabulary token set.
    """
    if not SCGPT_VOCAB_PATH.exists():
        return set()
    data = json.loads(SCGPT_VOCAB_PATH.read_text(encoding="utf-8"))
    return set(data.keys())


def standardize_var(var: pd.DataFrame) -> pd.DataFrame:
    """Standardize variable metadata columns.

    Inputs:
        var: Input gene metadata table.

    Outputs:
        pd.DataFrame: Standardized gene metadata table.
    """
    var = var.copy()
    if "gene_name" not in var.columns:
        if "feature_name" in var.columns:
            var["gene_name"] = var["feature_name"].astype(str)
        else:
            var["gene_name"] = pd.Index(var.index).astype(str)
    if "feature_id" not in var.columns:
        if "gene_ids" in var.columns:
            var["feature_id"] = var["gene_ids"].astype(str)
        else:
            var["feature_id"] = pd.Index(var.index).astype(str)
    for column in REQUIRED_VAR_COLUMNS:
        var[column] = var[column].astype(str)
    return var


def fill_required_obs_columns(obs: pd.DataFrame, defaults: dict[str, str]) -> pd.DataFrame:
    """Ensure the shared project `obs` schema exists.

    Inputs:
        obs: Input observation metadata.
        defaults: Default values by column.

    Outputs:
        pd.DataFrame: Observation table with all required columns.
    """
    obs = obs.copy()
    for column in REQUIRED_OBS_COLUMNS:
        if column not in obs.columns:
            obs[column] = defaults.get(column, "NA")
        obs[column] = obs[column].astype(str)
    return obs


def infer_gene_overlap_ratio(gene_names: Iterable[str], vocab: set[str]) -> float:
    """Compute the fraction of genes present in the scGPT vocabulary.

    Inputs:
        gene_names: Gene names from the processed dataset.
        vocab: scGPT vocabulary token set.

    Outputs:
        float: Overlap ratio between 0.0 and 1.0.
    """
    gene_names = [str(name) for name in gene_names]
    if not gene_names or not vocab:
        return 0.0
    overlap = np.sum([name in vocab for name in gene_names])
    return float(overlap / len(gene_names))
