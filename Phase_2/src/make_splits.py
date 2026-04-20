"""Create deterministic leakage-safe splits for Phase 2 datasets.

Inputs:
    Harmonized `.h5ad` files from `Phase_2/artifacts/processed/`.

Outputs:
    Updated `.h5ad` files with `obs['split']`, split manifests, and validation
    summaries in `Phase_2/artifacts/manifests/`.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import anndata as ad
import pandas as pd

from phase2_common import DATASET_SPECS, MANIFEST_ROOT, TABLE_ROOT, append_log, write_csv, write_json


def allocate_group_splits(groups: list[str]) -> dict[str, str]:
    """Allocate deterministic split labels to a list of groups.

    Inputs:
        groups: Sorted unique group identifiers.

    Outputs:
        dict[str, str]: Mapping from group to split label.
    """
    groups = sorted(groups)
    if not groups:
        return {}
    if len(groups) == 1:
        return {groups[0]: "train"}
    if len(groups) == 2:
        return {groups[0]: "train", groups[1]: "validation"}

    n_groups = len(groups)
    n_train = max(1, int(round(n_groups * 0.7)))
    n_val = max(1, int(round(n_groups * 0.15)))
    if n_train + n_val >= n_groups:
        n_train = max(1, n_groups - 2)
        n_val = 1
    mapping = {}
    for index, group in enumerate(groups):
        if index < n_train:
            mapping[group] = "train"
        elif index < n_train + n_val:
            mapping[group] = "validation"
        else:
            mapping[group] = "test"
    return mapping


def build_perturbation_summary_from_calls(spec) -> dict:
    """Build perturbation-group split manifests directly from protospacer calls.

    Inputs:
        spec: Dataset specification for `GSE200201`.

    Outputs:
        dict: Split summary.
    """
    perturbation_counts: dict[str, int] = {}
    for call_path in sorted(spec.extracted_dir.glob("*protospacer_calls.csv.gz")):
        sample_name = call_path.name
        if "RNAseq_single" not in sample_name:
            continue
        with gzip.open(call_path, "rt", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                feature_call = row.get("feature_call", "control") or "control"
                perturbation_gene = "|".join(sorted({token.split("_")[0] for token in feature_call.split("|") if token})) or "control"
                perturbation_counts[perturbation_gene] = perturbation_counts.get(perturbation_gene, 0) + 1

    groups = sorted(perturbation_counts.keys())
    group_mapping = allocate_group_splits(groups)
    write_csv(
        MANIFEST_ROOT / f"{spec.dataset_id}_group_splits.csv",
        [{"group": group, "split": split} for group, split in group_mapping.items()],
    )
    perturbation_rows = [
        {
            "perturbation_gene": perturbation_gene,
            "cells": count,
            "split": group_mapping.get(perturbation_gene, "unassigned"),
        }
        for perturbation_gene, count in sorted(perturbation_counts.items())
    ]
    write_csv(MANIFEST_ROOT / f"{spec.dataset_id}_perturbation_counts.csv", perturbation_rows)
    split_counts = (
        pd.DataFrame(perturbation_rows)
        .groupby("split", as_index=False)["cells"]
        .sum()
    )
    split_counts.to_csv(MANIFEST_ROOT / f"{spec.dataset_id}_cell_split_counts.csv", index=False)
    summary = {
        "dataset_id": spec.dataset_id,
        "group_column": "perturbation_gene",
        "split_counts": dict(zip(split_counts["split"], split_counts["cells"])),
        "status": "completed_metadata_only",
    }
    write_json(MANIFEST_ROOT / f"{spec.dataset_id}_split_summary.json", summary)
    append_log("Tested&Ran", f"{spec.dataset_id}: generated perturbation-level split manifests from protospacer call tables.")
    return summary


def make_dataset_splits(spec) -> dict:
    """Create splits for one processed dataset.

    Inputs:
        spec: Dataset specification.

    Outputs:
        dict: Split summary.
    """
    sample_manifest_path = TABLE_ROOT / f"{spec.dataset_id}_sample_manifest.csv"
    if spec.dataset_id == "GSE200201":
        return build_perturbation_summary_from_calls(spec)

    if not spec.processed_path.exists():
        if sample_manifest_path.exists() and sample_manifest_path.stat().st_size > 0:
            sample_manifest = pd.read_csv(sample_manifest_path)
            if spec.external_validation:
                sample_manifest["split"] = "external_validation"
                group_column = "patient_id" if "patient_id" in sample_manifest.columns else "sample_id"
                group_mapping = {str(value): "external_validation" for value in sorted(sample_manifest[group_column].astype(str).unique())}
            else:
                group_column = "patient_id" if "patient_id" in sample_manifest.columns else "sample_id"
                groups = sorted(sample_manifest[group_column].astype(str).unique())
                group_mapping = allocate_group_splits(groups)
                sample_manifest["split"] = sample_manifest[group_column].astype(str).map(group_mapping).fillna("unassigned")
            sample_manifest.to_csv(MANIFEST_ROOT / f"{spec.dataset_id}_sample_split_manifest.csv", index=False)
            split_counts = sample_manifest.groupby("split")["cells"].sum().reset_index(name="cells") if "cells" in sample_manifest.columns else sample_manifest["split"].value_counts().rename_axis("split").reset_index(name="cells")
            split_counts.to_csv(MANIFEST_ROOT / f"{spec.dataset_id}_cell_split_counts.csv", index=False)
            write_csv(MANIFEST_ROOT / f"{spec.dataset_id}_group_splits.csv", [{"group": group, "split": split} for group, split in group_mapping.items()])
            summary = {
                "dataset_id": spec.dataset_id,
                "group_column": group_column,
                "split_counts": dict(zip(split_counts["split"], split_counts["cells"])),
                "status": "completed_metadata_only",
            }
            write_json(MANIFEST_ROOT / f"{spec.dataset_id}_split_summary.json", summary)
            append_log("Tested&Ran", f"{spec.dataset_id}: generated metadata-level split manifests using group column `{group_column}`.")
            return summary
        summary = {"dataset_id": spec.dataset_id, "status": "skipped_missing_processed"}
        write_json(MANIFEST_ROOT / f"{spec.dataset_id}_split_summary.json", summary)
        return summary

    adata = ad.read_h5ad(spec.processed_path)
    if spec.external_validation:
        adata.obs["split"] = "external_validation"
        group_column = "patient_id"
        group_mapping = {value: "external_validation" for value in sorted(adata.obs[group_column].astype(str).unique())}
    elif spec.split_strategy == "perturbation":
        group_column = "perturbation_gene" if "perturbation_gene" in adata.obs else "sgRNA"
        groups = sorted([value for value in adata.obs[group_column].astype(str).unique() if value != "NA"])
        group_mapping = allocate_group_splits(groups)
        adata.obs["split"] = adata.obs[group_column].astype(str).map(group_mapping).fillna("unassigned")
    else:
        group_column = "patient_id"
        groups = sorted([value for value in adata.obs[group_column].astype(str).unique() if value != "NA"])
        group_mapping = allocate_group_splits(groups)
        adata.obs["split"] = adata.obs[group_column].astype(str).map(group_mapping).fillna("unassigned")

    adata.write_h5ad(spec.processed_path, compression="gzip")

    group_rows = [{"group": group, "split": split} for group, split in group_mapping.items()]
    split_counts = adata.obs["split"].value_counts(dropna=False).rename_axis("split").reset_index(name="cells")
    write_csv(MANIFEST_ROOT / f"{spec.dataset_id}_group_splits.csv", group_rows)
    split_counts.to_csv(MANIFEST_ROOT / f"{spec.dataset_id}_cell_split_counts.csv", index=False)

    summary = {
        "dataset_id": spec.dataset_id,
        "group_column": group_column,
        "split_counts": dict(zip(split_counts["split"], split_counts["cells"])),
        "status": "completed",
    }
    write_json(MANIFEST_ROOT / f"{spec.dataset_id}_split_summary.json", summary)
    append_log("Tested&Ran", f"{spec.dataset_id}: generated split manifests using group column `{group_column}`.")
    return summary


def validate_leakage() -> dict:
    """Validate split leakage for all processed datasets.

    Outputs:
        dict: Leakage validation summary.
    """
    validation = {}
    for spec in DATASET_SPECS:
        if spec.dataset_id == "GSE200201":
            split_path = MANIFEST_ROOT / f"{spec.dataset_id}_group_splits.csv"
            if split_path.exists() and split_path.stat().st_size > 0:
                frame = pd.read_csv(split_path)
                duplicated = frame.groupby("group")["split"].nunique().max() if not frame.empty else 0
                validation[spec.dataset_id] = {
                    "status": "completed",
                    "group_column": "perturbation_gene",
                    "max_split_assignments_per_group": int(duplicated),
                    "leakage_free": bool(duplicated <= 1),
                }
                continue
        sample_split_path = MANIFEST_ROOT / f"{spec.dataset_id}_sample_split_manifest.csv"
        if sample_split_path.exists() and sample_split_path.stat().st_size > 0:
            frame = pd.read_csv(sample_split_path)
            group_column = "patient_id" if "patient_id" in frame.columns else "sample_id"
            duplicated = frame.groupby(group_column)["split"].nunique().max() if not frame.empty else 0
            validation[spec.dataset_id] = {
                "status": "completed_metadata_only",
                "group_column": group_column,
                "max_split_assignments_per_group": int(duplicated),
                "leakage_free": bool(duplicated <= 1),
            }
            continue
        if not spec.processed_path.exists():
            validation[spec.dataset_id] = {"status": "skipped_missing_processed"}
            continue
        adata = ad.read_h5ad(spec.processed_path)
        if spec.external_validation:
            validation[spec.dataset_id] = {
                "status": "completed",
                "all_external_validation": bool((adata.obs["split"].astype(str) == "external_validation").all()),
            }
            continue

        group_column = "perturbation_gene" if spec.split_strategy == "perturbation" else "patient_id"
        frame = adata.obs[[group_column, "split"]].astype(str).drop_duplicates()
        duplicated = frame.groupby(group_column)["split"].nunique().max() if not frame.empty else 0
        validation[spec.dataset_id] = {
            "status": "completed",
            "group_column": group_column,
            "max_split_assignments_per_group": int(duplicated),
            "leakage_free": bool(duplicated <= 1),
        }

    write_json(MANIFEST_ROOT / "split_validation.json", validation)
    return validation


def make_all_splits() -> list[dict]:
    """Create splits for all processed datasets and validate leakage.

    Outputs:
        list[dict]: Per-dataset split summaries.
    """
    summaries = [make_dataset_splits(spec) for spec in DATASET_SPECS]
    validate_leakage()
    return summaries


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Outputs:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Generate Phase 2 split manifests.")
    return parser.parse_args()


def main() -> int:
    """Entry point for split generation.

    Outputs:
        int: Process exit code.
    """
    parse_args()
    make_all_splits()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
