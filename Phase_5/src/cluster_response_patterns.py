"""Cluster Phase 5 perturbation-response patterns.

Inputs:
    - Response norm tables and response-vector metadata from Phase 5 heterogeneity analysis.

Outputs:
    - Patient and patient-state response matrices.
    - PCA coordinate tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from phase5_common import DEFAULT_CONFIG_PATH, PREDICTION_ROOT, TABLE_ROOT, append_phase5_log, ensure_phase5_dirs, resolve_mode_config, write_json


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Cluster Phase 5 response patterns.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode config.")
    return parser.parse_args()


def build_norm_matrix(frame: pd.DataFrame, index_columns: list[str], value_column: str) -> pd.DataFrame:
    """Build a perturbation-by-group response matrix.

    Inputs:
        frame: Long-form response table.
        index_columns: Columns defining the row identity.
        value_column: Numeric value column.

    Returns:
        pd.DataFrame: Wide response matrix.
    """
    frame = frame.copy()
    frame["row_id"] = frame[index_columns].astype(str).agg("|".join, axis=1)
    matrix = frame.pivot_table(index="row_id", columns="perturbation_gene", values=value_column, aggfunc="mean", fill_value=0.0)
    matrix = matrix.sort_index(axis=0).sort_index(axis=1)
    return matrix


def build_pca_table(vector_path: Path, metadata_path: Path, output_path: Path, label_columns: list[str]) -> pd.DataFrame:
    """Run PCA on stored response vectors and write coordinates.

    Inputs:
        vector_path: `.npz` vector path.
        metadata_path: Metadata CSV path.
        output_path: Output CSV path.
        label_columns: Metadata columns to retain.

    Returns:
        pd.DataFrame: PCA coordinate table.
    """
    vectors = np.load(vector_path)["vectors"]
    metadata = pd.read_csv(metadata_path)
    if vectors.shape[0] == 0:
        frame = metadata.copy()
        for column in ("pc1", "pc2"):
            frame[column] = []
        frame.to_csv(output_path, index=False)
        return frame
    pca = PCA(n_components=2)
    coords = pca.fit_transform(vectors)
    frame = metadata[label_columns].copy()
    frame["pc1"] = coords[:, 0]
    frame["pc2"] = coords[:, 1]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame


def cluster_patterns(config_path: Path, test: bool) -> dict:
    """Build response matrices and PCA tables for Phase 5.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode config.

    Returns:
        dict: Clustering summary.
    """
    ensure_phase5_dirs()
    resolve_mode_config(config_path, test=test)

    patient_norm_path = TABLE_ROOT / "patient_response_norms.csv"
    patient_state_norm_path = TABLE_ROOT / "patient_state_response_norms.csv"
    if patient_norm_path.exists() and patient_norm_path.stat().st_size > 1:
        patient_norms = pd.read_csv(patient_norm_path)
    else:
        patient_norms = pd.DataFrame(columns=["model", "patient_id", "perturbation_gene", "delta_l2_norm"])
    if patient_state_norm_path.exists() and patient_state_norm_path.stat().st_size > 1:
        patient_state_norms = pd.read_csv(patient_state_norm_path)
    else:
        patient_state_norms = pd.DataFrame(columns=["model", "patient_id", "analysis_state", "perturbation_gene", "delta_l2_norm"])

    patient_shapes = {}
    patient_state_shapes = {}
    patient_pca_rows = {}
    patient_state_pca_rows = {}

    for model_name in sorted(set(patient_norms["model"].astype(str).tolist() + patient_state_norms["model"].astype(str).tolist())):
        patient_subset = patient_norms[patient_norms["model"] == model_name].copy()
        if not patient_subset.empty:
            patient_matrix = build_norm_matrix(
                patient_subset,
                index_columns=["patient_id"],
                value_column="delta_l2_norm",
            )
            patient_matrix.index.name = "patient_id"
            patient_matrix.to_csv(TABLE_ROOT / f"{model_name}_patient_response_norm_matrix.csv")
            patient_shapes[model_name] = list(patient_matrix.shape)
        else:
            patient_shapes[model_name] = [0, 0]

        state_subset = patient_state_norms[patient_state_norms["model"] == model_name].copy()
        if not state_subset.empty:
            patient_state_matrix = build_norm_matrix(
                state_subset,
                index_columns=["patient_id", "analysis_state"],
                value_column="delta_l2_norm",
            )
            patient_state_matrix.index.name = "patient_id|analysis_state"
            patient_state_matrix.to_csv(TABLE_ROOT / f"{model_name}_patient_state_response_norm_matrix.csv")
            patient_state_shapes[model_name] = list(patient_state_matrix.shape)
        else:
            patient_state_shapes[model_name] = [0, 0]

        patient_vector_path = PREDICTION_ROOT / f"{model_name}_patient_response_vectors.npz"
        patient_vector_meta_path = PREDICTION_ROOT / f"{model_name}_patient_response_vectors.csv"
        if (
            patient_vector_path.exists()
            and patient_vector_meta_path.exists()
            and patient_vector_meta_path.stat().st_size > 1
        ):
            patient_pca = build_pca_table(
                patient_vector_path,
                patient_vector_meta_path,
                TABLE_ROOT / f"{model_name}_patient_response_pca.csv",
                label_columns=["patient_id", "perturbation_gene"],
            )
            patient_pca_rows[model_name] = int(len(patient_pca))
        else:
            patient_pca_rows[model_name] = 0

        patient_state_vector_path = PREDICTION_ROOT / f"{model_name}_patient_state_response_vectors.npz"
        patient_state_vector_meta_path = PREDICTION_ROOT / f"{model_name}_patient_state_response_vectors.csv"
        if (
            patient_state_vector_path.exists()
            and patient_state_vector_meta_path.exists()
            and patient_state_vector_meta_path.stat().st_size > 1
        ):
            patient_state_pca = build_pca_table(
                patient_state_vector_path,
                patient_state_vector_meta_path,
                TABLE_ROOT / f"{model_name}_patient_state_response_pca.csv",
                label_columns=["patient_id", "analysis_state", "perturbation_gene"],
            )
            patient_state_pca_rows[model_name] = int(len(patient_state_pca))
        else:
            patient_state_pca_rows[model_name] = 0

    summary = {
        "patient_matrix_shape": patient_shapes,
        "patient_state_matrix_shape": patient_state_shapes,
        "patient_pca_rows": patient_pca_rows,
        "patient_state_pca_rows": patient_state_pca_rows,
    }
    write_json(TABLE_ROOT / "cluster_summary.json", summary)
    append_phase5_log("Completed Phase 5 response-pattern clustering and PCA preparation.")
    return summary


def main() -> int:
    """Entry point for clustering.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = cluster_patterns(Path(args.config), test=args.test == "true")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Converts response norm tables into wide matrices and PCA coordinates.
# - Prepares clustering-ready artifacts for Phase 5 plotting and interpretation.
