"""Prepare harmonized Phase 4 patient-tissue datasets.

Inputs:
    - Phase 2 sample manifests for `GSE116256` and `GSE130756`.
    - Dense gene-by-cell text matrices.
    - Phase 1 scGPT vocabulary file.

Outputs:
    - Harmonized tissue `.h5ad` files under `Phase_4/artifacts/data/`.
    - Dataset summary JSON files.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from phase4_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from phase4_common import (
    DEFAULT_CONFIG_PATH,
    append_phase4_log,
    build_gene_id_array,
    ensure_phase4_dirs,
    infer_external_malignancy_label,
    infer_tissue_condition,
    load_checkpoint_vocab,
    merge_split_manifest,
    resolve_mode_config,
    strip_feature_dup_suffix,
    unique_feature_ids,
    write_json,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Prepare Phase 4 patient-tissue data.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 4 JSON config path.")
    parser.add_argument("--dataset", default="all", choices=("all", "GSE116256", "GSE130756"), help="Dataset to prepare.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode limits.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional override for maximum sample count.")
    parser.add_argument("--max-cells-per-sample", type=int, default=None, help="Optional override for maximum cells per sample.")
    parser.add_argument("--gse116256-output", default="Phase_4/artifacts/data/GSE116256_tissue.h5ad", help="Output path for GSE116256.")
    parser.add_argument("--gse130756-output", default="Phase_4/artifacts/data/GSE130756_external.h5ad", help="Output path for GSE130756.")
    return parser.parse_args()


def load_dense_gene_by_cell_text(path: Path, max_cells: int | None = None) -> tuple[sparse.csr_matrix, pd.DataFrame, pd.Index]:
    """Load a dense gene-by-cell text matrix into sparse CSR format.

    Inputs:
        path: Dense matrix path.
        max_cells: Optional cap on retained cells.

    Returns:
        tuple[sparse.csr_matrix, pd.DataFrame, pd.Index]: Cell-by-gene matrix,
        variable table, and ordered cell-barcode index.
    """
    print(f"[Phase 4] Loading dense matrix from {path}")
    gene_names: list[str] = []
    cell_rows: list[int] = []
    gene_cols: list[int] = []
    values_data: list[float] = []

    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        cell_names = [token.strip() for token in header[1:]]
        if max_cells is not None:
            cell_names = cell_names[: max_cells]
        for gene_index, line in enumerate(handle):
            line = line.rstrip("\n")
            if not line:
                continue
            gene_name, value_text = line.split("\t", 1)
            vector = np.fromstring(value_text, sep="\t", dtype=np.float32)
            if max_cells is not None:
                vector = vector[: len(cell_names)]
            nonzero_idx = np.flatnonzero(vector)
            if nonzero_idx.size > 0:
                cell_rows.extend(nonzero_idx.tolist())
                gene_cols.extend([gene_index] * int(nonzero_idx.size))
                values_data.extend(vector[nonzero_idx].astype(np.float32).tolist())
            gene_names.append(gene_name.strip())

    feature_ids = unique_feature_ids(gene_names)
    var = pd.DataFrame({"feature_id": feature_ids, "gene_name": gene_names}, index=feature_ids)
    var.index.name = None
    matrix = sparse.csr_matrix(
        (np.asarray(values_data, dtype=np.float32), (np.asarray(cell_rows), np.asarray(gene_cols))),
        shape=(len(cell_names), len(gene_names)),
        dtype=np.float32,
    )
    return matrix, var, pd.Index(cell_names, name=None)


def load_annotation_table(path: Path | None, cell_names: pd.Index) -> pd.DataFrame:
    """Load and align an optional cell-annotation table.

    Inputs:
        path: Annotation table path or `None`.
        cell_names: Ordered cell-barcode index from the matrix.

    Returns:
        pd.DataFrame: Annotation table aligned to `cell_names`.
    """
    if path is None or not path.exists():
        return pd.DataFrame(index=cell_names)
    frame = pd.read_csv(path, sep="\t", compression="infer")
    first_column = frame.columns[0]
    frame[first_column] = frame[first_column].astype(str)
    frame = frame.drop_duplicates(subset=[first_column]).set_index(first_column)
    return frame.reindex(cell_names)


def build_obs_for_gse116256(sample_row: pd.Series, cell_names: pd.Index, annotation_frame: pd.DataFrame) -> pd.DataFrame:
    """Build a standardized observation table for `GSE116256`.

    Inputs:
        sample_row: Sample-manifest row.
        cell_names: Ordered cell-barcode index.
        annotation_frame: Aligned annotation table.

    Returns:
        pd.DataFrame: Standardized `obs` table.
    """
    prediction_rf2 = annotation_frame.get("PredictionRF2", pd.Series(index=cell_names, dtype="object")).fillna("unknown").astype(str)
    prediction_refined = annotation_frame.get("PredictionRefined", pd.Series(index=cell_names, dtype="object")).fillna("unknown").astype(str)
    celltype_anno = annotation_frame.get("CellType", pd.Series(index=cell_names, dtype="object")).fillna("unknown").astype(str)
    number_of_genes = annotation_frame.get("NumberOfGenes", pd.Series(index=cell_names, dtype=float)).fillna(0)
    transcriptome_umis = annotation_frame.get("TranscriptomeUMIs", pd.Series(index=cell_names, dtype=float)).fillna(0)

    obs = pd.DataFrame(
        {
            "dataset_id": ["GSE116256"] * len(cell_names),
            "source_type": ["patient_tissue"] * len(cell_names),
            "sample_id": [str(sample_row["sample_id"])] * len(cell_names),
            "patient_id": [str(sample_row["patient_id"])] * len(cell_names),
            "cell_line_id": ["NA"] * len(cell_names),
            "condition": [infer_tissue_condition(str(sample_row["sample_id"]))] * len(cell_names),
            "perturbation_gene": ["none"] * len(cell_names),
            "sgRNA": ["none"] * len(cell_names),
            "cell_label": celltype_anno.tolist(),
            "split": [str(sample_row.get("split", "unassigned"))] * len(cell_names),
            "malignancy_label": prediction_refined.tolist(),
            "batch_id": [str(sample_row["sample_id"])] * len(cell_names),
            "prediction_rf2": prediction_rf2.tolist(),
            "prediction_refined": prediction_refined.tolist(),
            "celltype_anno": celltype_anno.tolist(),
            "number_of_genes": number_of_genes.astype(float).tolist(),
            "transcriptome_umis": transcriptome_umis.astype(float).tolist(),
            "cell_barcode": cell_names.astype(str).tolist(),
        },
        index=[f"{sample_row['sample_id']}::{barcode}" for barcode in cell_names.astype(str)],
    )
    obs.index.name = None
    return obs


def build_obs_for_gse130756(sample_row: pd.Series, cell_names: pd.Index) -> pd.DataFrame:
    """Build a standardized observation table for `GSE130756`.

    Inputs:
        sample_row: Sample-manifest row.
        cell_names: Ordered cell-barcode index.

    Returns:
        pd.DataFrame: Standardized `obs` table.
    """
    inferred_label = infer_external_malignancy_label(str(sample_row["sample_id"]))
    obs = pd.DataFrame(
        {
            "dataset_id": ["GSE130756"] * len(cell_names),
            "source_type": ["external_validation"] * len(cell_names),
            "sample_id": [str(sample_row["sample_id"])] * len(cell_names),
            "patient_id": [str(sample_row["patient_id"])] * len(cell_names),
            "cell_line_id": ["NA"] * len(cell_names),
            "condition": [infer_tissue_condition(str(sample_row["sample_id"]))] * len(cell_names),
            "perturbation_gene": ["none"] * len(cell_names),
            "sgRNA": ["none"] * len(cell_names),
            "cell_label": ["unknown"] * len(cell_names),
            "split": [str(sample_row.get("split", "external_validation"))] * len(cell_names),
            "malignancy_label": [inferred_label] * len(cell_names),
            "batch_id": [str(sample_row["sample_id"])] * len(cell_names),
            "cell_barcode": cell_names.astype(str).tolist(),
        },
        index=[f"{sample_row['sample_id']}::{barcode}" for barcode in cell_names.astype(str)],
    )
    obs.index.name = None
    return obs


def harmonize_dataset(
    dataset_id: str,
    manifest: pd.DataFrame,
    vocab: dict[str, int],
    output_h5ad: Path,
    max_samples: int | None,
    max_cells_per_sample: int | None,
) -> dict:
    """Convert one Phase 4 dataset into harmonized `AnnData`.

    Inputs:
        dataset_id: Dataset identifier.
        manifest: Merged sample manifest with split labels.
        vocab: scGPT vocabulary mapping.
        output_h5ad: Target h5ad path.
        max_samples: Optional sample cap.
        max_cells_per_sample: Optional per-sample cell cap.

    Returns:
        dict: Dataset-preparation summary.
    """
    ensure_phase4_dirs()
    records = []
    sample_adatas = []
    work_manifest = manifest.copy()
    if max_samples is not None:
        work_manifest = work_manifest.iloc[: max_samples].copy()

    for _, sample_row in work_manifest.iterrows():
        matrix_path = Path(sample_row["file_path"])
        matrix, var, cell_names = load_dense_gene_by_cell_text(matrix_path, max_cells=max_cells_per_sample)
        if dataset_id == "GSE116256":
            anno_path = matrix_path.with_name(matrix_path.name.replace(".dem.txt.gz", ".anno.txt.gz"))
            annotation_frame = load_annotation_table(anno_path, cell_names)
            obs = build_obs_for_gse116256(sample_row, cell_names, annotation_frame)
        else:
            obs = build_obs_for_gse130756(sample_row, cell_names)
        sample_adata = ad.AnnData(X=matrix, obs=obs, var=var)
        sample_adata.var_names_make_unique()
        sample_adatas.append(sample_adata)
        records.append(
            {
                "sample_id": str(sample_row["sample_id"]),
                "patient_id": str(sample_row["patient_id"]),
                "split": str(sample_row.get("split", "external_validation" if dataset_id == "GSE130756" else "unassigned")),
                "cells_loaded": int(sample_adata.n_obs),
                "genes_loaded": int(sample_adata.n_vars),
            }
        )

    if not sample_adatas:
        raise ValueError(f"No sample matrices were loaded for {dataset_id}.")

    combined = ad.concat(sample_adatas, axis=0, join="outer", merge="same", fill_value=0)
    combined.var.index = combined.var.index.astype(str)
    combined.var.index.name = None
    if "gene_name" not in combined.var.columns:
        combined.var["gene_name"] = [strip_feature_dup_suffix(feature_id) for feature_id in combined.var_names.astype(str)]
    else:
        combined.var["gene_name"] = combined.var["gene_name"].fillna(
            pd.Series([strip_feature_dup_suffix(feature_id) for feature_id in combined.var_names.astype(str)], index=combined.var_names)
        ).astype(str)
    combined.var["feature_id"] = combined.var_names.astype(str)
    combined.var["id_in_vocab"] = build_gene_id_array(combined.var["gene_name"].astype(str).tolist(), vocab)
    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    combined.write_h5ad(output_h5ad, compression="gzip")

    summary = {
        "dataset_id": dataset_id,
        "status": "prepared",
        "n_cells": int(combined.n_obs),
        "n_genes": int(combined.n_vars),
        "n_patients": int(combined.obs["patient_id"].astype(str).nunique()),
        "n_samples": int(combined.obs["sample_id"].astype(str).nunique()),
        "split_counts": combined.obs["split"].astype(str).value_counts().to_dict(),
        "malignancy_counts": combined.obs["malignancy_label"].astype(str).value_counts().to_dict(),
        "mapped_genes": int((combined.var["id_in_vocab"].to_numpy() >= 0).sum()),
        "output_h5ad": str(output_h5ad),
        "samples_loaded": records,
    }
    write_json(output_h5ad.with_suffix(".summary.json"), summary)
    append_phase4_log(f"{dataset_id}: wrote harmonized tissue AnnData to {output_h5ad}.")
    return summary


def prepare_all(args: argparse.Namespace) -> dict:
    """Prepare one or both Phase 4 tissue datasets.

    Inputs:
        args: Parsed CLI arguments.

    Returns:
        dict: Combined preparation summary.
    """
    ensure_runtime_env()
    ensure_phase4_dirs()
    resolved = resolve_mode_config(Path(args.config), test=args.test == "true")
    vocab = load_checkpoint_vocab(Path(resolved["vocab_path"]))
    max_samples = args.max_samples if args.max_samples is not None else resolved.get("max_samples")
    max_cells_per_sample = args.max_cells_per_sample if args.max_cells_per_sample is not None else resolved.get("max_cells_per_sample")

    summaries = {}
    if args.dataset in ("all", "GSE116256"):
        manifest_116256 = merge_split_manifest(
            Path(resolved["gse116256_manifest"]),
            Path(resolved["gse116256_split_manifest"]),
        )
        summaries["GSE116256"] = harmonize_dataset(
            dataset_id="GSE116256",
            manifest=manifest_116256,
            vocab=vocab,
            output_h5ad=Path(args.gse116256_output),
            max_samples=max_samples,
            max_cells_per_sample=max_cells_per_sample,
        )
    if args.dataset in ("all", "GSE130756"):
        manifest_130756 = merge_split_manifest(
            Path(resolved["gse130756_manifest"]),
            Path(resolved["gse130756_split_manifest"]),
        )
        summaries["GSE130756"] = harmonize_dataset(
            dataset_id="GSE130756",
            manifest=manifest_130756,
            vocab=vocab,
            output_h5ad=Path(args.gse130756_output),
            max_samples=max_samples if max_samples is not None else resolved.get("max_external_samples"),
            max_cells_per_sample=max_cells_per_sample if max_cells_per_sample is not None else resolved.get("external_eval_max_cells_per_sample"),
        )
    return summaries


def main() -> int:
    """Entry point for Phase 4 tissue-data preparation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    print(f"[Phase 4] Starting tissue-data preparation. dataset={args.dataset}, test_mode={args.test}")
    summaries = prepare_all(args)
    print(f"[Phase 4] Tissue-data preparation finished for datasets: {', '.join(sorted(summaries))}")
    print(pd.Series({key: value["n_cells"] for key, value in summaries.items()}).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Converts dense Phase 2 tissue cohorts into harmonized Phase 4 AnnData files.
# - Supports both GSE116256 training tissue data and bounded GSE130756 external data.
