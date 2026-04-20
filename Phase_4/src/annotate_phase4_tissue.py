"""Apply lightweight annotation rules to Phase 4 tissue datasets.

Inputs:
    - Harmonized Phase 4 tissue `.h5ad` files.

Outputs:
    - Annotated `.h5ad` files with standardized `cell_label` and
      `malignancy_label`.
    - Annotation summary JSON files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phase4_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import pandas as pd

from phase4_common import DEFAULT_CONFIG_PATH, append_phase4_log, ensure_phase4_dirs, write_json


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Annotate Phase 4 tissue datasets.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 4 JSON config path.")
    parser.add_argument("--input-h5ad", required=True, help="Input tissue h5ad.")
    parser.add_argument("--output-h5ad", required=True, help="Output annotated h5ad.")
    return parser.parse_args()


def normalize_malignancy_labels(raw_values: pd.Series, fallback_values: pd.Series | None = None) -> pd.Series:
    """Normalize malignancy labels to a compact vocabulary.

    Inputs:
        raw_values: Primary malignancy label series.
        fallback_values: Optional fallback label series.

    Returns:
        pd.Series: Normalized malignancy labels.
    """
    normalized = raw_values.fillna("unknown").astype(str).str.lower()
    if fallback_values is not None:
        fallback = fallback_values.fillna("unknown").astype(str).str.lower()
    else:
        fallback = pd.Series(["unknown"] * len(normalized), index=normalized.index)
    result = []
    for index, token in normalized.items():
        if "malig" in token:
            result.append("malignant")
        elif "normal" in token:
            result.append("normal")
        elif token in {"unknown", "nan", ""}:
            fallback_token = fallback.loc[index]
            if "malig" in fallback_token:
                result.append("malignant")
            elif "normal" in fallback_token:
                result.append("normal")
            else:
                result.append("unknown")
        else:
            result.append(token)
    return pd.Series(result, index=normalized.index, dtype="object")


def annotate_dataset(input_h5ad: Path, output_h5ad: Path) -> dict:
    """Annotate a harmonized Phase 4 tissue dataset.

    Inputs:
        input_h5ad: Input tissue h5ad.
        output_h5ad: Output annotated h5ad.

    Returns:
        dict: Annotation summary.
    """
    ensure_phase4_dirs()
    print(f"[Phase 4] Annotating tissue dataset: {input_h5ad}")
    adata = ad.read_h5ad(input_h5ad)

    if "celltype_anno" in adata.obs.columns:
        adata.obs["cell_label"] = adata.obs["celltype_anno"].fillna("unknown").astype(str)
    else:
        adata.obs["cell_label"] = adata.obs.get("cell_label", pd.Series(index=adata.obs_names, dtype="object")).fillna("unknown").astype(str)

    if "prediction_refined" in adata.obs.columns:
        adata.obs["malignancy_label"] = normalize_malignancy_labels(
            adata.obs["prediction_refined"],
            adata.obs.get("prediction_rf2"),
        )
    else:
        adata.obs["malignancy_label"] = adata.obs.get("malignancy_label", pd.Series(index=adata.obs_names, dtype="object")).fillna("unknown").astype(str)

    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_h5ad, compression="gzip")

    summary = {
        "input_h5ad": str(input_h5ad),
        "output_h5ad": str(output_h5ad),
        "dataset_id": str(adata.obs["dataset_id"].astype(str).iloc[0]) if adata.n_obs > 0 else "unknown",
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "cell_label_counts": adata.obs["cell_label"].astype(str).value_counts().to_dict(),
        "malignancy_counts": adata.obs["malignancy_label"].astype(str).value_counts().to_dict(),
    }
    write_json(output_h5ad.with_suffix(".summary.json"), summary)
    append_phase4_log(f"Annotated Phase 4 tissue dataset at {output_h5ad}.")
    return summary


def main() -> int:
    """Entry point for Phase 4 tissue annotation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = annotate_dataset(Path(args.input_h5ad), Path(args.output_h5ad))
    print(f"[Phase 4] Annotation finished for {summary['dataset_id']} with {summary['n_cells']} cells.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Applies lightweight metadata-driven annotation to Phase 4 tissue datasets.
# - Produces annotated h5ad files and summary JSON outputs for downstream training.
