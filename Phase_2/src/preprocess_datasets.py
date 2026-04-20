"""Preprocess and harmonize Phase 2 AML datasets.

Inputs:
    Extracted dataset contents from `Phase_2/artifacts/extracted/`.

Outputs:
    Harmonized `.h5ad` files, dataset summaries, and per-sample manifests.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import re
from pathlib import Path
from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io as scipy_io
from scipy import sparse

from phase2_common import (
    DATASET_SPECS,
    MANIFEST_ROOT,
    PROCESSED_ROOT,
    REQUIRED_OBS_COLUMNS,
    TABLE_ROOT,
    append_log,
    ensure_phase_directories,
    fill_required_obs_columns,
    infer_gene_overlap_ratio,
    load_scgpt_vocab,
    standardize_var,
    write_csv,
    write_json,
)


BARCODE_COLUMNS = ["barcode", "barcodes", "cell_barcode", "cell", "cell_id", "cellid"]
PATIENT_COLUMNS = ["patient", "patient_id", "donor", "donor_id"]
PERTURBATION_COLUMNS = ["perturbation_gene", "target_gene", "target", "gene", "guide_target"]
SGRNA_COLUMNS = ["sgrna", "sg_rna", "guide", "guide_id", "guide_name"]
CELL_LINE_COLUMNS = ["cell_line", "cellline"]
CONDITION_COLUMNS = ["condition", "treatment", "state"]
CELL_LABEL_COLUMNS = ["cell_type", "celltype", "annotation", "label", "cluster"]


def open_text(path: Path):
    """Open a plain-text or gzipped text file.

    Inputs:
        path: Input file path.

    Outputs:
        file object: Readable handle.
    """
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def read_table(path: Path) -> pd.DataFrame:
    """Read a metadata table with inferred delimiter and compression.

    Inputs:
        path: Table path.

    Outputs:
        pd.DataFrame: Loaded table.
    """
    sep = "," if ".csv" in path.name.lower() else "\t"
    return pd.read_csv(path, sep=sep, compression="infer", low_memory=False)


def extract_sample_name_from_path(path: Path) -> str:
    """Extract a sample name from a supplementary file path.

    Inputs:
        path: Supplementary file path.

    Outputs:
        str: Sample identifier stripped of GSM prefix and format suffixes.
    """
    name = path.name
    name = re.sub(r"^GSM\d+_", "", name)
    name = re.sub(r"(\.cells\.tsv\.gz|\.genes\.tsv\.gz|\.matrix\.mtx\.gz|\.protospacer_calls\.csv\.gz|\.dem\.txt\.gz|\.anno\.txt\.gz|_dge\.txt\.gz|\.h5ad|\.h5)$", "", name)
    return name


def infer_patient_from_sample_name(sample_name: str) -> str:
    """Infer a patient identifier from a sample name.

    Inputs:
        sample_name: Sample identifier.

    Outputs:
        str: Inferred patient identifier.
    """
    if re.search(r"-(D\d+|POST|Pre|Post)$", sample_name):
        return re.sub(r"-(D\d+|POST|Pre|Post)$", "", sample_name)
    if re.search(r"_(Pre|Post)$", sample_name):
        return re.sub(r"_(Pre|Post)$", "", sample_name)
    return sample_name


def find_triplet_groups(dataset_dir: Path) -> list[dict]:
    """Find directories containing 10x matrix triplets.

    Inputs:
        dataset_dir: Extracted dataset directory.

    Outputs:
        list[dict]: Triplet descriptors with matrix, features, and barcodes files.
    """
    grouped_paths: dict[str, dict[str, Path]] = {}
    for path in sorted(dataset_dir.rglob("*")):
        if not path.is_file():
            continue
        lower_name = path.name.lower()
        sample_name = extract_sample_name_from_path(path)
        bucket = grouped_paths.setdefault(sample_name, {})
        if lower_name.endswith(".matrix.mtx.gz"):
            bucket["matrix_path"] = path
        elif lower_name.endswith(".genes.tsv.gz") or lower_name.endswith(".features.tsv.gz"):
            bucket["features_path"] = path
        elif lower_name.endswith(".cells.tsv.gz") or lower_name.endswith(".barcodes.tsv.gz"):
            bucket["barcodes_path"] = path

    groups = []
    for sample_name, bucket in grouped_paths.items():
        if {"matrix_path", "features_path", "barcodes_path"} <= set(bucket):
            groups.append(
                {
                    "sample_name": sample_name,
                    "matrix_path": bucket["matrix_path"],
                    "features_path": bucket["features_path"],
                    "barcodes_path": bucket["barcodes_path"],
                }
            )
    return sorted(groups, key=lambda item: item["sample_name"])


def find_direct_files(dataset_dir: Path, suffixes: tuple[str, ...]) -> list[Path]:
    """Find files with supported suffixes under a dataset directory.

    Inputs:
        dataset_dir: Extracted dataset directory.
        suffixes: Suffix tuple to match.

    Outputs:
        list[Path]: Matching files.
    """
    return [path for path in sorted(dataset_dir.rglob("*")) if path.is_file() and path.name.lower().endswith(suffixes)]


def load_triplet_group(group: dict) -> ad.AnnData:
    """Load a 10x matrix triplet into AnnData.

    Inputs:
        group: Triplet descriptor.

    Outputs:
        ad.AnnData: Loaded counts object.
    """
    features = pd.read_csv(group["features_path"], sep="\t", header=None, compression="infer")
    barcodes = pd.read_csv(group["barcodes_path"], sep="\t", header=None, compression="infer")

    feature_id = features.iloc[:, 0].astype(str)
    gene_name = features.iloc[:, 1].astype(str) if features.shape[1] > 1 else feature_id
    var = pd.DataFrame({"feature_id": feature_id, "gene_name": gene_name}, index=gene_name.astype(str))
    var.index.name = None
    obs = pd.DataFrame(index=barcodes.iloc[:, 0].astype(str))
    obs.index.name = None

    raw_matrix = scipy_io.mmread(group["matrix_path"]).tocsr()
    n_cells = len(obs)
    n_genes = len(var)
    if raw_matrix.shape == (n_cells, n_genes):
        matrix = raw_matrix
    elif raw_matrix.shape == (n_genes, n_cells):
        matrix = raw_matrix.transpose().tocsr()
    else:
        raise ValueError(
            f"Matrix shape {raw_matrix.shape} does not match "
            f"cells={n_cells} and genes={n_genes} for {group['sample_name']}."
        )

    adata = ad.AnnData(X=matrix, obs=obs, var=var)
    adata.var_names_make_unique()
    return adata


def read_supported_direct_file(path: Path) -> Optional[ad.AnnData]:
    """Read a supported direct matrix file.

    Inputs:
        path: Candidate file path.

    Outputs:
        Optional[ad.AnnData]: Loaded AnnData or `None` if unsupported.
    """
    lower_name = path.name.lower()
    if lower_name.endswith(".h5ad"):
        return ad.read_h5ad(path)
    if lower_name.endswith(".h5"):
        try:
            return sc.read_10x_h5(path)
        except Exception:
            return None
    return None


def summarize_dense_matrix(path: Path) -> dict:
    """Summarize a dense gene-by-cell text matrix without loading it fully.

    Inputs:
        path: Dense matrix file path.

    Outputs:
        dict: Summary including sample name, cell count, and gene count.
    """
    sample_name = extract_sample_name_from_path(path)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        n_cells = max(0, len(header) - 1)
        n_genes = sum(1 for _ in reader)

    return {
        "sample_name": sample_name,
        "cells": n_cells,
        "genes": n_genes,
        "source_format": "dense_gene_by_cell_text",
        "file_path": str(path),
    }


def normalize_barcode_index(index: pd.Index) -> pd.Index:
    """Normalize barcode strings for metadata joins.

    Inputs:
        index: Observation index.

    Outputs:
        pd.Index: Normalized barcode index.
    """
    values = index.astype(str).str.replace(r"-1$", "", regex=True)
    return pd.Index(values)


def choose_metadata_table(dataset_dir: Path, obs_index: pd.Index) -> Optional[pd.DataFrame]:
    """Choose the metadata table with the highest barcode overlap.

    Inputs:
        dataset_dir: Extracted dataset directory.
        obs_index: Cell barcode index.

    Outputs:
        Optional[pd.DataFrame]: Best matching metadata table.
    """
    best_overlap = 0
    best_table = None
    normalized_obs = set(normalize_barcode_index(obs_index))
    table_paths = find_direct_files(dataset_dir, (".tsv", ".tsv.gz", ".txt", ".txt.gz", ".csv", ".csv.gz"))

    for path in table_paths:
        try:
            table = read_table(path)
        except Exception:
            continue
        lowered = {column.lower(): column for column in table.columns}
        barcode_column = next((lowered[column] for column in BARCODE_COLUMNS if column in lowered), None)
        if barcode_column is None:
            continue
        overlap = len(set(table[barcode_column].astype(str).str.replace(r"-1$", "", regex=True)) & normalized_obs)
        if overlap > best_overlap:
            best_overlap = overlap
            best_table = table

    return best_table


def infer_sample_defaults(dataset_id: str, sample_name: str, source_type: str) -> dict[str, str]:
    """Infer default metadata values from the dataset ID and sample name.

    Inputs:
        dataset_id: Dataset accession.
        sample_name: Sample identifier.
        source_type: Standardized source type.

    Outputs:
        dict[str, str]: Default metadata values.
    """
    defaults = {
        "dataset_id": dataset_id,
        "source_type": source_type,
        "sample_id": sample_name,
        "patient_id": sample_name if source_type == "patient_tissue" else "NA",
        "cell_line_id": sample_name if source_type == "perturb_seq" else "NA",
        "condition": "baseline",
        "perturbation_gene": "control" if source_type == "perturb_seq" else "NA",
        "sgRNA": "control" if source_type == "perturb_seq" else "NA",
        "cell_label": "unknown",
        "split": "unassigned",
    }

    if source_type == "patient_tissue":
        defaults["patient_id"] = infer_patient_from_sample_name(sample_name)

    if source_type == "perturb_seq":
        tokens = sample_name.split("_")
        defaults["cell_line_id"] = tokens[0] if tokens else "NA"
        defaults["condition"] = "_".join(tokens[1:]) if len(tokens) > 1 else "baseline"
        defaults["perturbation_gene"] = "control"
        defaults["sgRNA"] = "control"

    return defaults


def merge_metadata_table(
    adata: ad.AnnData,
    metadata_table: Optional[pd.DataFrame],
    defaults: dict[str, str],
) -> ad.AnnData:
    """Merge a metadata table into AnnData observations.

    Inputs:
        adata: Input AnnData.
        metadata_table: Candidate metadata table.
        defaults: Default values for required columns.

    Outputs:
        ad.AnnData: AnnData with merged standardized observation metadata.
    """
    obs = adata.obs.copy()
    obs.index = obs.index.astype(str)

    if metadata_table is not None:
        lowered = {column.lower(): column for column in metadata_table.columns}
        barcode_column = next((lowered[column] for column in BARCODE_COLUMNS if column in lowered), None)
        if barcode_column is not None:
            table = metadata_table.copy()
            table.index = table[barcode_column].astype(str).str.replace(r"-1$", "", regex=True)
            obs_join = pd.DataFrame(index=normalize_barcode_index(obs.index))
            obs_join["__obs_index__"] = obs.index.values
            merged = obs_join.join(table, how="left")
            merged.index = merged["__obs_index__"].astype(str)
            merged = merged.drop(columns=["__obs_index__"])
            obs = obs.join(merged, how="left")

            lowered = {column.lower(): column for column in obs.columns}
            for candidate in PATIENT_COLUMNS:
                if candidate in lowered:
                    obs["patient_id"] = obs[lowered[candidate]].fillna(defaults["patient_id"]).astype(str)
            for candidate in PERTURBATION_COLUMNS:
                if candidate in lowered:
                    obs["perturbation_gene"] = obs[lowered[candidate]].fillna(defaults["perturbation_gene"]).astype(str)
            for candidate in SGRNA_COLUMNS:
                if candidate in lowered:
                    obs["sgRNA"] = obs[lowered[candidate]].fillna(defaults["sgRNA"]).astype(str)
            for candidate in CELL_LINE_COLUMNS:
                if candidate in lowered:
                    obs["cell_line_id"] = obs[lowered[candidate]].fillna(defaults["cell_line_id"]).astype(str)
            for candidate in CONDITION_COLUMNS:
                if candidate in lowered:
                    obs["condition"] = obs[lowered[candidate]].fillna(defaults["condition"]).astype(str)
            for candidate in CELL_LABEL_COLUMNS:
                if candidate in lowered:
                    obs["cell_label"] = obs[lowered[candidate]].fillna(defaults["cell_label"]).astype(str)
            if "feature_call" in lowered:
                feature_column = lowered["feature_call"]
                obs["sgRNA"] = obs[feature_column].fillna(defaults["sgRNA"]).astype(str)
                parsed_genes = (
                    obs[feature_column]
                    .fillna(defaults["perturbation_gene"])
                    .astype(str)
                    .str.split("|", regex=False)
                    .apply(lambda values: "|".join(sorted({value.split("_")[0] for value in values if value})))
                )
                obs["perturbation_gene"] = parsed_genes.replace("", defaults["perturbation_gene"]).astype(str)

    obs = fill_required_obs_columns(obs, defaults)
    adata.obs = obs
    return adata


def compute_qc_metrics(adata: ad.AnnData) -> ad.AnnData:
    """Compute standard QC metrics.

    Inputs:
        adata: Input AnnData.

    Outputs:
        ad.AnnData: AnnData with QC metrics in `obs`.
    """
    adata.var_names_make_unique()
    adata.var["mt"] = adata.var["gene_name"].astype(str).str.upper().str.startswith("MT-")
    adata.var["ribo"] = adata.var["gene_name"].astype(str).str.upper().str.match(r"^(RPS|RPL)")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo"], inplace=True, percent_top=None, log1p=False)
    return adata


def normalize_counts(adata: ad.AnnData) -> ad.AnnData:
    """Preserve raw counts and create a normalized log1p expression matrix.

    Inputs:
        adata: Input AnnData.

    Outputs:
        ad.AnnData: AnnData with raw counts in `layers['counts']` and normalized `X`.
    """
    counts = adata.X.copy()
    adata.layers["counts"] = counts
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def summarize_adata(adata: ad.AnnData, dataset_id: str) -> dict:
    """Create a dataset-level summary.

    Inputs:
        adata: Harmonized AnnData.
        dataset_id: Dataset accession.

    Outputs:
        dict: Dataset summary.
    """
    vocab = load_scgpt_vocab()
    return {
        "dataset_id": dataset_id,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "samples": int(adata.obs["sample_id"].nunique()) if "sample_id" in adata.obs else 0,
        "patients": int(adata.obs["patient_id"].replace("NA", np.nan).dropna().nunique()) if "patient_id" in adata.obs else 0,
        "perturbations": int(adata.obs["perturbation_gene"].replace("NA", np.nan).dropna().nunique()) if "perturbation_gene" in adata.obs else 0,
        "gene_overlap_ratio_scgpt": infer_gene_overlap_ratio(adata.var["gene_name"].astype(str), vocab),
        "status": "processed",
    }


def harmonize_dataset(spec) -> dict:
    """Harmonize one extracted dataset into AnnData.

    Inputs:
        spec: Dataset specification.

    Outputs:
        dict: Dataset processing summary.
    """
    triplet_groups = find_triplet_groups(spec.extracted_dir)
    skipped_triplet_groups: list[dict] = []
    if spec.dataset_id == "GSE200201":
        kept_groups = []
        for group in triplet_groups:
            if "RNAseq_single" in group["sample_name"]:
                kept_groups.append(group)
            else:
                skipped_triplet_groups.append(
                    {
                        "dataset_id": spec.dataset_id,
                        "sample_name": group["sample_name"],
                        "reason": "Skipped in Phase 2 harmonization because combo/SHARE-seq matrices are too large for the Phase 2 proof-of-concept data package.",
                    }
                )
        triplet_groups = kept_groups
        if skipped_triplet_groups:
            write_csv(TABLE_ROOT / f"{spec.dataset_id}_skipped_triplet_groups.csv", skipped_triplet_groups)
            append_log("Tested&Ran", f"{spec.dataset_id}: skipped {len(skipped_triplet_groups)} non-single perturbation matrices during Phase 2 harmonization.")
    direct_files = find_direct_files(spec.extracted_dir, (".h5ad", ".h5"))
    dense_matrix_files = find_direct_files(spec.extracted_dir, (".dem.txt.gz", "_dge.txt.gz"))
    sample_adatas: list[ad.AnnData] = []
    sample_rows: list[dict] = []

    if triplet_groups:
        for group in triplet_groups:
            adata = load_triplet_group(group)
            defaults = infer_sample_defaults(spec.dataset_id, group["sample_name"], spec.source_type)
            metadata_table = choose_metadata_table(spec.extracted_dir, adata.obs.index)
            adata = merge_metadata_table(adata, metadata_table, defaults)
            if spec.dataset_id == "GSE200201" and "feature_call" in adata.obs.columns:
                adata = adata[adata.obs["feature_call"].notna()].copy()
            adata.obs_names = pd.Index([f"{defaults['sample_id']}::{barcode}" for barcode in adata.obs_names.astype(str)])
            adata.obs.index.name = None
            adata.var = standardize_var(adata.var)
            adata = compute_qc_metrics(adata)
            adata = normalize_counts(adata)
            sample_adatas.append(adata)
            sample_rows.append(
                {
                    "dataset_id": spec.dataset_id,
                    "sample_name": group["sample_name"],
                    "cells": int(adata.n_obs),
                    "genes": int(adata.n_vars),
                    "source_format": "10x_triplet",
                }
            )
    else:
        for direct_file in direct_files:
            adata = read_supported_direct_file(direct_file)
            if adata is None:
                continue
            sample_name = direct_file.stem.replace(".h5", "")
            defaults = infer_sample_defaults(spec.dataset_id, sample_name, spec.source_type)
            metadata_table = choose_metadata_table(spec.extracted_dir, adata.obs.index)
            adata = merge_metadata_table(adata, metadata_table, defaults)
            adata.var = standardize_var(adata.var)
            adata = compute_qc_metrics(adata)
            adata = normalize_counts(adata)
            sample_adatas.append(adata)
            sample_rows.append(
                {
                    "dataset_id": spec.dataset_id,
                    "sample_name": sample_name,
                    "cells": int(adata.n_obs),
                    "genes": int(adata.n_vars),
                    "source_format": direct_file.suffix,
                }
            )

    if sample_adatas:
        combined = ad.concat(sample_adatas, axis=0, join="outer", merge="same", fill_value=0)
        combined.obs = fill_required_obs_columns(combined.obs, {})
        combined.var = standardize_var(combined.var)
        combined.write_h5ad(spec.processed_path, compression="gzip")

        summary = summarize_adata(combined, spec.dataset_id)
        write_json(TABLE_ROOT / f"{spec.dataset_id}_summary.json", summary)
        write_csv(TABLE_ROOT / f"{spec.dataset_id}_sample_manifest.csv", sample_rows)
        append_log("Tested&Ran", f"{spec.dataset_id}: wrote harmonized AnnData to {spec.processed_path}.")
        return summary

    if dense_matrix_files:
        dense_rows = []
        for dense_path in dense_matrix_files:
            row = summarize_dense_matrix(dense_path)
            defaults = infer_sample_defaults(spec.dataset_id, row["sample_name"], spec.source_type)
            row["dataset_id"] = spec.dataset_id
            row["patient_id"] = defaults["patient_id"]
            row["sample_id"] = row["sample_name"]
            dense_rows.append(row)

        summary = {
            "dataset_id": spec.dataset_id,
            "status": "metadata_only_dense_dge",
            "reason": "Dense gene-by-cell text matrices detected; sample-level summaries were generated without full matrix conversion.",
            "n_samples": len(dense_rows),
            "n_cells_total": int(sum(row["cells"] for row in dense_rows)),
            "n_genes_max": int(max(row["genes"] for row in dense_rows)) if dense_rows else 0,
            "patients": int(pd.Series([row["patient_id"] for row in dense_rows]).nunique()) if dense_rows else 0,
        }
        write_csv(TABLE_ROOT / f"{spec.dataset_id}_sample_manifest.csv", dense_rows)
        write_json(TABLE_ROOT / f"{spec.dataset_id}_summary.json", summary)
        append_log("Tested&Ran", f"{spec.dataset_id}: generated metadata-only dense-matrix summary because full conversion is deferred for the current supplementary layout.")
        return summary

    if not sample_adatas:
        summary = {
            "dataset_id": spec.dataset_id,
            "status": "metadata_only",
            "reason": "No parseable matrix files were detected in the extracted supplementary archive.",
        }
        write_json(TABLE_ROOT / f"{spec.dataset_id}_summary.json", summary)
        append_log("Tested&Ran", f"{spec.dataset_id}: no parseable matrices found; wrote metadata-only summary.")
        return summary


def preprocess_all() -> list[dict]:
    """Preprocess all Phase 2 datasets.

    Outputs:
        list[dict]: Processing summaries.
    """
    ensure_phase_directories()
    summaries = [harmonize_dataset(spec) for spec in DATASET_SPECS]
    write_json(MANIFEST_ROOT / "preprocess_summary.json", summaries)
    return summaries


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Outputs:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Preprocess Phase 2 AML datasets.")
    return parser.parse_args()


def main() -> int:
    """Entry point for Phase 2 preprocessing.

    Outputs:
        int: Process exit code.
    """
    parse_args()
    summaries = preprocess_all()
    return 0 if any(summary.get("status") == "processed" for summary in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
