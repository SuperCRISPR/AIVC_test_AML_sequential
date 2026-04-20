"""Build a compact guide-called perturbation dataset for Phase 3.

Inputs:
    - Extracted `GSE200201` supplementary files from Phase 2.
    - Phase 2 perturbation-group split manifest.
    - Phase 1 scGPT vocabulary file.

Outputs:
    - `Phase_3/artifacts/data/GSE200201_called_cells.h5ad`
    - `Phase_3/artifacts/data/GSE200201_called_cells_summary.json`
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import io as scipy_io
from scipy import sparse

from phase3_common import (
    DEFAULT_CONFIG_PATH,
    PHASE2_EXTRACTED,
    append_phase3_log,
    build_gene_id_array,
    ensure_phase3_dirs,
    is_control_perturbation,
    load_checkpoint_vocab,
    parse_feature_call,
    resolve_mode_config,
    write_json,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Prepare compact perturbation data for Phase 3.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to the Phase 3 JSON config.")
    parser.add_argument("--output-h5ad", default="Phase_3/artifacts/data/GSE200201_called_cells.h5ad", help="Output h5ad path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode config for bounded preparation.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on the number of samples to process.")
    parser.add_argument("--max-cells-per-sample", type=int, default=None, help="Optional cap on the number of cells kept per sample.")
    return parser.parse_args()


def sample_name_from_path(path: Path) -> str:
    """Extract a sample name from a supplementary file name.

    Inputs:
        path: Supplementary file path.

    Returns:
        str: Sample identifier.
    """
    name = path.name
    name = name.replace(".cells.tsv.gz", "")
    name = name.replace(".genes.tsv.gz", "")
    name = name.replace(".matrix.mtx.gz", "")
    name = name.replace(".protospacer_calls.csv.gz", "")
    name = name.replace(".matrix.mtx", "")
    name = name.replace(".cells.tsv", "")
    name = name.replace(".genes.tsv", "")
    return name.split("_", 1)[1] if "_" in name else name


def find_single_triplets() -> list[dict]:
    """Find the single-perturbation RNA-seq triplets plus protospacer tables.

    Returns:
        list[dict]: Triplet descriptors.
    """
    groups: dict[str, dict[str, Path]] = {}
    for path in sorted(PHASE2_EXTRACTED.glob("*")):
        if not path.is_file():
            continue
        sample_name = sample_name_from_path(path)
        if "RNAseq_single" not in sample_name:
            continue
        bucket = groups.setdefault(sample_name, {"sample_name": sample_name})
        lower_name = path.name.lower()
        if lower_name.endswith(".cells.tsv.gz"):
            bucket["cells_path"] = path
        elif lower_name.endswith(".genes.tsv.gz"):
            bucket["genes_path"] = path
        elif lower_name.endswith(".matrix.mtx.gz"):
            bucket["matrix_path"] = path
        elif lower_name.endswith(".protospacer_calls.csv.gz"):
            bucket["calls_path"] = path

    result = []
    for sample_name, bucket in sorted(groups.items()):
        required = {"cells_path", "genes_path", "matrix_path", "calls_path"}
        if required <= set(bucket):
            result.append(bucket)
    return result


def load_triplet(group: dict) -> tuple[sparse.csr_matrix, pd.DataFrame, pd.Index]:
    """Load one supplementary triplet and orient it to cells x genes.

    Inputs:
        group: Triplet descriptor.

    Returns:
        tuple[sparse.csr_matrix, pd.DataFrame, pd.Index]: Matrix, var table, and barcode index.
    """
    genes = pd.read_csv(group["genes_path"], sep="\t", header=None, compression="infer")
    cells = pd.read_csv(group["cells_path"], sep="\t", header=None, compression="infer")
    feature_id = genes.iloc[:, 0].astype(str).to_numpy()
    gene_name = genes.iloc[:, 1].astype(str).to_numpy()
    var = pd.DataFrame(
        {
            "feature_id": feature_id,
            "gene_name": gene_name,
        },
        index=feature_id,
    )
    var.index.name = None
    cell_index = pd.Index(cells.iloc[:, 0].astype(str))

    raw_matrix = scipy_io.mmread(group["matrix_path"]).tocsr()
    if raw_matrix.shape == (len(cell_index), len(var)):
        matrix = raw_matrix
    elif raw_matrix.shape == (len(var), len(cell_index)):
        matrix = raw_matrix.transpose().tocsr()
    else:
        raise ValueError(
            f"Unexpected matrix shape {raw_matrix.shape} for {group['sample_name']} "
            f"with cells={len(cell_index)} and genes={len(var)}."
        )

    return matrix, var, cell_index


def load_calls(group: dict) -> pd.DataFrame:
    """Load protospacer call assignments for one sample.

    Inputs:
        group: Triplet descriptor.

    Returns:
        pd.DataFrame: Calls indexed by cell barcode.
    """
    calls = pd.read_csv(group["calls_path"], compression="infer")
    calls["cell_barcode"] = calls["cell_barcode"].astype(str)
    calls = calls.drop_duplicates(subset=["cell_barcode"])
    calls.index = calls["cell_barcode"]
    return calls


def load_split_map() -> dict[str, str]:
    """Build a perturbation split mapping targeting an 8:1:1-like cell ratio.

    Returns:
        dict[str, str]: `perturbation_gene -> split` mapping.
    """
    counts: dict[str, int] = {}
    for call_path in sorted(PHASE2_EXTRACTED.glob("*protospacer_calls.csv.gz")):
        sample_name = sample_name_from_path(call_path)
        if "RNAseq_single" not in sample_name:
            continue
        frame = pd.read_csv(call_path, compression="infer")
        if "feature_call" not in frame.columns:
            continue
        for feature_call in frame["feature_call"].astype(str):
            _, perturbation_gene = parse_feature_call(feature_call)
            counts[perturbation_gene] = counts.get(perturbation_gene, 0) + 1

    if not counts:
        return {}

    ratio_targets = {
        "train": 0.8,
        "validation": 0.1,
        "test": 0.1,
    }
    total = float(sum(counts.values()))
    target_cells = {split: total * ratio for split, ratio in ratio_targets.items()}
    current_cells = {split: 0.0 for split in ratio_targets}
    split_map: dict[str, str] = {}

    for perturbation_gene, cell_count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        best_split = min(
            ratio_targets,
            key=lambda split: (current_cells[split] / target_cells[split]) if target_cells[split] > 0 else float("inf"),
        )
        split_map[perturbation_gene] = best_split
        current_cells[best_split] += float(cell_count)
    return split_map


def build_sample_adata(group: dict, split_map: dict[str, str], max_cells_per_sample: int | None) -> ad.AnnData:
    """Build one called-cell AnnData object.

    Inputs:
        group: Triplet descriptor.
        split_map: Perturbation-gene split mapping.
        max_cells_per_sample: Optional cap for smoke/test preparation.

    Returns:
        ad.AnnData: Compact sample-level AnnData.
    """
    matrix, var, cell_index = load_triplet(group)
    calls = load_calls(group)
    matched = [barcode for barcode in cell_index if barcode in calls.index]
    if max_cells_per_sample is not None:
        matched = matched[:max_cells_per_sample]
    if not matched:
        raise ValueError(f"No protospacer-called cells found for {group['sample_name']}.")

    cell_lookup = pd.Series(np.arange(len(cell_index)), index=cell_index)
    take_rows = cell_lookup.loc[matched].to_numpy()
    matrix = matrix[take_rows, :].tocsr()
    calls = calls.loc[matched].copy()

    sgrnas = []
    perturbation_genes = []
    conditions = []
    for feature_call in calls["feature_call"].astype(str):
        sgRNA, perturbation_gene = parse_feature_call(feature_call)
        sgrnas.append(sgRNA)
        perturbation_genes.append(perturbation_gene)
        conditions.append("ctrl" if is_control_perturbation(perturbation_gene) else "perturbed")

    obs = pd.DataFrame(
        {
            "dataset_id": ["GSE200201"] * len(matched),
            "source_type": ["perturb_seq"] * len(matched),
            "sample_id": [group["sample_name"]] * len(matched),
            "patient_id": ["NA"] * len(matched),
            "cell_line_id": [group["sample_name"].split("_")[0]] * len(matched),
            "condition": conditions,
            "perturbation_gene": perturbation_genes,
            "sgRNA": sgrnas,
            "cell_label": ["unknown"] * len(matched),
            "split": [split_map.get(label, "unassigned") for label in perturbation_genes],
            "feature_call": calls["feature_call"].astype(str).tolist(),
            "num_features": calls["num_features"].tolist(),
            "num_umis": calls["num_umis"].astype(str).tolist(),
            "cell_barcode": matched,
        },
        index=[f"{group['sample_name']}::{barcode}" for barcode in matched],
    )
    obs.index.name = None

    adata = ad.AnnData(X=matrix, obs=obs, var=var)
    adata.var_names_make_unique()
    return adata


def prepare_dataset(
    config_path: Path,
    test: bool,
    output_h5ad: Path,
    max_samples: int | None,
    max_cells_per_sample: int | None,
) -> dict:
    """Prepare the compact Phase 3 perturbation dataset.

    Inputs:
        config_path: Config path.
        test: Whether test-mode config is used.
        output_h5ad: Target output path.
        max_samples: Optional max sample count.
        max_cells_per_sample: Optional max cells per sample.

    Returns:
        dict: Preparation summary.
    """
    ensure_phase3_dirs()
    config = resolve_mode_config(config_path, test=test)
    vocab = load_checkpoint_vocab(Path(config["vocab_path"]))
    split_map = load_split_map()

    groups = find_single_triplets()
    if max_samples is not None:
        groups = groups[:max_samples]

    sample_adatas = [build_sample_adata(group, split_map, max_cells_per_sample) for group in groups]
    reference_var = sample_adatas[0].var.copy()
    combined = ad.concat(sample_adatas, axis=0, join="outer", merge="same", fill_value=0)
    combined.var.index = combined.var.index.astype(str)
    combined.var.index.name = None
    if "gene_name" not in combined.var.columns or combined.var["gene_name"].isna().all():
        combined.var["gene_name"] = reference_var.reindex(combined.var_names)["gene_name"].astype(str).to_numpy()
    else:
        combined.var["gene_name"] = combined.var["gene_name"].fillna(
            reference_var.reindex(combined.var_names)["gene_name"]
        ).astype(str)
    combined.var["feature_id"] = combined.var_names.astype(str)
    combined.var["id_in_vocab"] = build_gene_id_array(combined.var["gene_name"].astype(str).tolist(), vocab)
    combined.write_h5ad(output_h5ad, compression="gzip")

    summary = {
        "dataset_id": "GSE200201",
        "status": "prepared",
        "samples": int(combined.obs["sample_id"].nunique()),
        "n_cells": int(combined.n_obs),
        "n_genes": int(combined.n_vars),
        "n_perturbations": int(combined.obs["perturbation_gene"].nunique()),
        "n_controls": int((combined.obs["condition"] == "ctrl").sum()),
        "split_counts": combined.obs["split"].value_counts().to_dict(),
        "output_h5ad": str(output_h5ad),
    }
    write_json(output_h5ad.with_suffix(".summary.json"), summary)
    append_phase3_log(f"Prepared compact perturbation dataset at {output_h5ad}.")
    return summary


def main() -> int:
    """Entry point for compact Phase 3 data preparation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    config_path = Path(args.config)
    summary = prepare_dataset(
        config_path=config_path,
        test=args.test == "true",
        output_h5ad=Path(args.output_h5ad),
        max_samples=args.max_samples,
        max_cells_per_sample=args.max_cells_per_sample,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
