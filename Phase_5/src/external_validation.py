"""External cohort validation (GSE130756) for Phase 5 generalization evaluation.

This script evaluates three models on the GSE130756 external AML cohort,
which was not used during training:
- Phase 1 frozen pretrained model
- Phase 3 perturb-finetuned model
- Phase 4 tissue-adapted model

It performs evaluations that mirror the internal (GSE116256) analysis:

1. Tissue reconstruction metrics (MSE, MAE, Pearson) on the external cohort.
2. Cross-patient / cross-state distance structure analysis, including the
   generalization ratio R = D(same_patient_diff_state) / D(diff_patient_same_state).
3. Bootstrap stability on the external cohort with a smaller B.
4. Internal vs external distance-structure correlation.

If the GSE130756 annotated h5ad file does not yet exist, the script prints
instructions for preparing it and exits gracefully.

Inputs:
    - Phase 5 config JSON.
    - GSE130756 annotated h5ad (prepared by Phase 4's prepare + annotate).
    - Phase 1 checkpoint directory and Phase 3/4 checkpoints.
    - Existing internal pairwise distance and top-20 perturbation tables.

Outputs:
    - Under `Phase_5/artifacts/external_validation/`:
        - `external_reconstruction_metrics.csv`
        - `external_pairwise_distances.csv`
        - `external_distance_category_summary.csv`
        - `external_generalization_ratio.csv`
        - `external_generalization_ratio_status.json`
        - `external_structure_diagnostics.json`
        - `internal_vs_external_structure_correlation.csv`
        - `external_bootstrap_summary.csv`
        - `figures/external_distance_category_boxplot.png`
        - `figures/external_generalization_ratio.png`
        - `figures/internal_vs_external_correlation.png`
        - `external_validation_summary.json`
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
from pathlib import Path

from phase5_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy import sparse
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained

from phase5_common import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    TABLE_ROOT,
    append_phase5_log,
    build_gene_id_array,
    ensure_phase5_dirs,
    infer_analysis_state,
    load_checkpoint_vocab,
    load_phase4_selected_gene_names,
    resolve_mode_config,
    set_random_seed,
    write_json,
)


sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------------

EXTERNAL_ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "external_validation"
EXTERNAL_FIGURE_ROOT = EXTERNAL_ROOT / "figures"


# ---------------------------------------------------------------------------
# Model / data helpers (self-contained)
# ---------------------------------------------------------------------------

def resolve_torch_device(requested_device: str, allow_cpu_fallback: bool) -> torch.device:
    """Resolve runtime device with explicit CUDA preference handling.

    Inputs:
        requested_device: Device token from config, e.g. `cuda` or `cpu`.
        allow_cpu_fallback: Whether CPU fallback is allowed when CUDA is requested.

    Returns:
        torch.device: Resolved device object.
    """
    token = str(requested_device).lower().strip()
    if token == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if allow_cpu_fallback:
            print("[External] WARNING: CUDA requested but unavailable. Falling back to CPU.", flush=True)
            return torch.device("cpu")
        raise RuntimeError(
            "CUDA is required by current settings (`device: cuda`) but is unavailable in this runtime. "
            "Use `--allow-cpu-fallback true` only for debugging, or run in a CUDA-ready environment."
        )
    if token == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device setting: {requested_device}")

def build_model_from_state(
    pretrained_checkpoint_dir: Path,
    state_path: Path,
    device: torch.device,
) -> TransformerGenerator:
    """Build and load a scGPT model from a state dict.

    Inputs:
        pretrained_checkpoint_dir: Phase 1 checkpoint directory.
        state_path: State-dict path.
        device: Torch device.

    Returns:
        TransformerGenerator: Loaded model in eval mode.
    """
    config = json.loads(
        (pretrained_checkpoint_dir / "args.json").read_text(encoding="utf-8")
    )
    vocab = GeneVocab.from_file(pretrained_checkpoint_dir / "vocab.json")
    for token in ("<pad>", "<cls>", "<eoc>"):
        if token not in vocab:
            vocab.append_token(token)
    model = TransformerGenerator(
        ntoken=len(vocab),
        d_model=config["embsize"],
        nhead=config["nheads"],
        d_hid=config["d_hid"],
        nlayers=config["nlayers"],
        nlayers_cls=config["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=config["dropout"],
        pad_token=config["pad_token"],
        pad_value=config["pad_value"],
        explicit_zero_prob=False,
        use_fast_transformer=False,
    )
    load_pretrained(model, torch.load(state_path, map_location=device), verbose=False)
    model.to(device)
    model.eval()
    return model


def fast_dense_matrix(adata: ad.AnnData, selected_gene_names: list[str]) -> np.ndarray:
    """Extract a dense matrix aligned to selected gene names (vectorized).

    Inputs:
        adata: Input AnnData.
        selected_gene_names: Ordered selected gene-name list.

    Returns:
        np.ndarray: Dense matrix of shape (cells, selected_genes).
    """
    gene_series = (
        adata.var["gene_name"].astype(str)
        if "gene_name" in adata.var.columns
        else adata.var_names.astype(str)
    )
    gene_name_to_var_idx: dict[str, int] = {}
    for var_idx, gene_name in enumerate(gene_series):
        gene_name_to_var_idx.setdefault(gene_name, var_idx)
    var_indices: list[int] = []
    for gene_name in selected_gene_names:
        var_indices.append(gene_name_to_var_idx.get(gene_name, -1))
    n_obs = adata.n_obs
    n_genes = len(selected_gene_names)
    result = np.zeros((n_obs, n_genes), dtype=np.float32)
    X = adata.X
    if hasattr(X, "tocsr"):
        X = X.tocsr()
    for col_idx, var_idx in enumerate(var_indices):
        if var_idx < 0:
            continue
        col_data = X[:, var_idx]
        if hasattr(col_data, "toarray"):
            col_data = np.asarray(col_data.todense()).ravel()
        else:
            col_data = np.asarray(col_data).ravel()
        result[:, col_idx] = col_data.astype(np.float32)
    return result


def release_memory(*objects) -> None:
    """Release Python and CUDA memory.

    Inputs:
        *objects: Objects to delete.

    Outputs:
        None. Frees CPU and GPU memory where possible.
    """
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_group_matrix(
    model: TransformerGenerator,
    values: np.ndarray,
    gene_ids: np.ndarray,
    pert_gene_idx: int | None,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Predict a group-level matrix with optional perturbation flag.

    Inputs:
        model: Loaded scGPT model.
        values: Dense expression matrix (rows = groups/samples).
        gene_ids: Vocabulary ID array.
        pert_gene_idx: Optional selected-gene index to flag as perturbed.
        device: Torch device.
        batch_size: Inference batch size.

    Returns:
        np.ndarray: Predicted dense matrix.
    """
    gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, values.shape[0], batch_size):
            stop = min(start + batch_size, values.shape[0])
            batch_values = torch.from_numpy(
                values[start:stop].astype(np.float32)
            ).to(device)
            batch_flags = torch.zeros_like(
                batch_values, dtype=torch.long, device=device
            )
            if pert_gene_idx is not None:
                batch_flags[:, pert_gene_idx] = 1
            src = gene_id_tensor.unsqueeze(0).repeat(batch_values.size(0), 1)
            padding_mask = torch.zeros_like(
                batch_values, dtype=torch.bool, device=device
            )
            output = model(
                src, batch_values, batch_flags, padding_mask,
                CLS=False, CCE=False, MVC=False, ECS=False,
            )["mlm_output"]
            outputs.append(output.cpu().numpy())
    if not outputs:
        return np.zeros((0, values.shape[1]), dtype=np.float32)
    return np.concatenate(outputs, axis=0)


def predict_matrix(
    model: TransformerGenerator,
    values: np.ndarray,
    gene_ids: np.ndarray,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """Run model prediction on a dense matrix in serial batches (no perturbation).

    Inputs:
        model: Loaded scGPT model.
        values: Dense expression matrix.
        gene_ids: Vocabulary ID array.
        device: Torch device.
        batch_size: Inference batch size.

    Returns:
        np.ndarray: Predicted dense matrix.
    """
    gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, values.shape[0], batch_size):
            stop = min(start + batch_size, values.shape[0])
            batch_values = torch.from_numpy(
                values[start:stop].astype(np.float32)
            ).to(device)
            batch_flags = torch.zeros_like(
                batch_values, dtype=torch.long, device=device
            )
            src = gene_id_tensor.unsqueeze(0).repeat(batch_values.size(0), 1)
            padding_mask = torch.zeros_like(
                batch_values, dtype=torch.bool, device=device
            )
            output = model(
                src, batch_values, batch_flags, padding_mask,
                CLS=False, CCE=False, MVC=False, ECS=False,
            )["mlm_output"]
            predictions.append(output.cpu().numpy())
    if not predictions:
        return np.zeros((0, values.shape[1]), dtype=np.float32)
    return np.concatenate(predictions, axis=0)


def infer_external_malignancy(sample_id: str) -> str:
    """Infer malignancy label for GSE130756 sample IDs.

    Inputs:
        sample_id: Sample identifier (e.g. P01, N01).

    Returns:
        str: `malignant`, `normal`, or `unknown`.
    """
    token = str(sample_id).upper()
    if token.startswith("N"):
        return "normal"
    if token.startswith("P"):
        return "malignant"
    return "unknown"


# ---------------------------------------------------------------------------
# Data preparation for GSE130756
# ---------------------------------------------------------------------------

def prepare_gse130756_h5ad(
    config_path: Path,
    output_h5ad: Path,
    max_samples: int | None = None,
    max_cells_per_sample: int | None = 2000,
    test: bool = False,
    force_prepare: bool = False,
) -> Path:
    """Prepare GSE130756 from raw DGE files into an annotated h5ad.

    This replicates the Phase 4 prepare + annotate pipeline so the user does
    not need to run separate Phase 4 commands.  If the h5ad already exists,
    it is returned directly.

    Inputs:
        config_path: Phase 5 config path.
        output_h5ad: Target h5ad path.
        max_samples: Maximum number of samples to load.
        max_cells_per_sample: Maximum cells per sample (for memory control).
        test: Whether to use test-mode config.
        force_prepare: Whether to rebuild even when output already exists.

    Returns:
        Path: Path to the prepared h5ad.
    """
    if output_h5ad.exists() and (not force_prepare):
        print(f"[External] GSE130756 h5ad already exists: {output_h5ad}")
        return output_h5ad
    if output_h5ad.exists() and force_prepare:
        print(f"[External] Force re-prepare enabled. Rebuilding: {output_h5ad}")

    if max_cells_per_sample is not None and int(max_cells_per_sample) <= 0:
        max_cells_per_sample = None

    print("[External] GSE130756 h5ad not found. Preparing from raw DGE files...")
    resolved = resolve_mode_config(config_path, test=test)

    # Locate Phase 4 config paths
    phase4_config_path = PROJECT_ROOT / "Phase_4" / "src" / "configs" / "phase4_scgpt_tissue.json"
    if not phase4_config_path.exists():
        raise FileNotFoundError(
            f"Phase 4 config not found at {phase4_config_path}. "
            "Cannot prepare GSE130756 automatically."
        )

    # Load manifests
    sample_manifest_path = Path(resolved.get(
        "gse130756_manifest",
        str(PROJECT_ROOT / "Phase_2" / "artifacts" / "tables" / "GSE130756_sample_manifest.csv"),
    ))
    split_manifest_path = Path(resolved.get(
        "gse130756_split_manifest",
        str(PROJECT_ROOT / "Phase_2" / "artifacts" / "manifests" / "GSE130756_sample_split_manifest.csv"),
    ))

    if not sample_manifest_path.exists():
        raise FileNotFoundError(
            f"GSE130756 sample manifest not found: {sample_manifest_path}"
        )

    sample_manifest = pd.read_csv(sample_manifest_path)
    if split_manifest_path.exists():
        split_manifest = pd.read_csv(split_manifest_path)
        if "split" not in sample_manifest.columns and "split" in split_manifest.columns:
            sample_manifest = sample_manifest.merge(
                split_manifest[["sample_name", "split"]],
                on="sample_name", how="left",
            )
            sample_manifest["split"] = sample_manifest["split"].fillna("external_validation")

    if max_samples is not None:
        sample_manifest = sample_manifest.head(max_samples)

    vocab = load_checkpoint_vocab(
        Path(resolved["pretrained_checkpoint_dir"]) / "vocab.json"
    )

    # Load each sample DGE
    sample_adatas: list[ad.AnnData] = []
    for _, row in sample_manifest.iterrows():
        matrix_path = Path(row["file_path"])
        if not matrix_path.exists():
            print(f"  [External] Skipping missing file: {matrix_path}")
            continue
        print(f"  [External] Loading {row['sample_id']} from {matrix_path.name}")

        gene_names: list[str] = []
        cell_rows: list[int] = []
        gene_cols: list[int] = []
        values_data: list[float] = []

        with gzip.open(matrix_path, "rt", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline().rstrip("\n").split("\t")
            cell_names = [token.strip() for token in header[1:]]
            if max_cells_per_sample is not None:
                cell_names = cell_names[:max_cells_per_sample]
            for gene_index, line in enumerate(handle):
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("\t", 1)
                gene_name = parts[0].strip()
                value_text = parts[1]
                vector = np.fromstring(value_text, sep="\t", dtype=np.float32)
                if max_cells_per_sample is not None:
                    vector = vector[:len(cell_names)]
                nonzero_idx = np.flatnonzero(vector)
                if nonzero_idx.size > 0:
                    cell_rows.extend(nonzero_idx.tolist())
                    gene_cols.extend([gene_index] * int(nonzero_idx.size))
                    values_data.extend(vector[nonzero_idx].astype(np.float32).tolist())
                gene_names.append(gene_name)

        # Make gene names unique
        seen: dict[str, int] = {}
        unique_gene_names: list[str] = []
        for gn in gene_names:
            if gn in seen:
                seen[gn] += 1
                unique_gene_names.append(f"{gn}_{seen[gn]}")
            else:
                seen[gn] = 0
                unique_gene_names.append(gn)

        var = pd.DataFrame(
            {"gene_name": gene_names, "feature_id": unique_gene_names},
            index=unique_gene_names,
        )
        var.index.name = None
        matrix = sparse.csr_matrix(
            (np.asarray(values_data, dtype=np.float32),
             (np.asarray(cell_rows), np.asarray(gene_cols))),
            shape=(len(cell_names), len(gene_names)),
            dtype=np.float32,
        )

        # Build obs
        malignancy = infer_external_malignancy(str(row["sample_id"]))
        obs = pd.DataFrame({
            "dataset_id": ["GSE130756"] * len(cell_names),
            "source_type": ["external_validation"] * len(cell_names),
            "sample_id": [str(row["sample_id"])] * len(cell_names),
            "patient_id": [str(row["patient_id"])] * len(cell_names),
            "cell_line_id": ["NA"] * len(cell_names),
            "condition": ["untreated"] * len(cell_names),
            "perturbation_gene": ["none"] * len(cell_names),
            "sgRNA": ["none"] * len(cell_names),
            "cell_label": ["unknown"] * len(cell_names),
            "split": [str(row.get("split", "external_validation"))] * len(cell_names),
            "malignancy_label": [malignancy] * len(cell_names),
            "batch_id": [str(row["sample_id"])] * len(cell_names),
        })

        sample_adata = ad.AnnData(X=matrix, obs=obs, var=var)
        sample_adata.var_names_make_unique()
        sample_adatas.append(sample_adata)

    if not sample_adatas:
        raise ValueError("No GSE130756 samples could be loaded.")

    combined = ad.concat(sample_adatas, axis=0, join="outer", merge="same", fill_value=0)
    combined.var.index = combined.var.index.astype(str)
    combined.var.index.name = None
    if "gene_name" not in combined.var.columns:
        combined.var["gene_name"] = combined.var_names.astype(str)
    else:
        combined.var["gene_name"] = combined.var["gene_name"].fillna(
            pd.Series(combined.var_names.astype(str), index=combined.var_names)
        ).astype(str)
    combined.var["feature_id"] = combined.var_names.astype(str)
    combined.var["id_in_vocab"] = build_gene_id_array(
        combined.var["gene_name"].astype(str).tolist(), vocab
    )

    # Add analysis_state column
    combined.obs["analysis_state"] = [
        infer_analysis_state(
            str(cell_label), str(malignancy_label)
        )
        for cell_label, malignancy_label in zip(
            combined.obs["cell_label"].astype(str),
            combined.obs["malignancy_label"].astype(str),
        )
    ]

    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    combined.write_h5ad(output_h5ad, compression="gzip")
    print(f"[External] Wrote GSE130756 h5ad: {output_h5ad} "
          f"({combined.n_obs} cells, {combined.n_vars} genes)")
    release_memory(combined, *sample_adatas)
    return output_h5ad


# ---------------------------------------------------------------------------
# Evaluation functions
# ---------------------------------------------------------------------------

def compute_reconstruction_metrics(
    pred: np.ndarray, truth: np.ndarray,
) -> dict:
    """Compute reconstruction metrics on external data.

    Inputs:
        pred: Predicted expression matrix.
        truth: Ground-truth expression matrix.

    Returns:
        dict: MSE, MAE, Pearson correlation.
    """
    mse = float(np.mean((pred - truth) ** 2))
    mae = float(np.mean(np.abs(pred - truth)))
    if np.std(pred.mean(axis=0)) > 0 and np.std(truth.mean(axis=0)) > 0:
        pearson = float(pearsonr(pred.mean(axis=0), truth.mean(axis=0))[0])
    else:
        pearson = 0.0
    return {
        "mse": mse,
        "mae": mae,
        "pearson_mean_expression": pearson,
        "log10_mse": float(np.log10(max(mse, 1e-12))),
        "log10_mae": float(np.log10(max(mae, 1e-12))),
    }


def build_group_means_with_indices(
    adata: ad.AnnData,
    selected_gene_names: list[str],
    group_columns: list[str],
    min_cells: int,
) -> tuple[np.ndarray, pd.DataFrame, list[list[int]]]:
    """Build group-mean expression profiles with cell index tracking.

    Inputs:
        adata: AnnData (with analysis_state column).
        selected_gene_names: Ordered selected gene names.
        group_columns: Grouping columns.
        min_cells: Minimum cells per group.

    Returns:
        tuple: (group_mean_matrix, group_metadata, per_group_cell_indices)
    """
    matrix = fast_dense_matrix(adata, selected_gene_names)
    obs = adata.obs.copy()
    group_frame = obs[group_columns].astype(str).copy()
    group_frame["row_index"] = np.arange(adata.n_obs)

    records: list[dict] = []
    mean_rows: list[np.ndarray] = []
    cell_indices_list: list[list[int]] = []
    for group_key, frame in group_frame.groupby(group_columns):
        if len(frame) < min_cells:
            continue
        indices = frame["row_index"].to_numpy()
        mean_vector = matrix[indices].mean(axis=0)
        if isinstance(group_key, tuple):
            metadata = {col: val for col, val in zip(group_columns, group_key)}
        else:
            metadata = {group_columns[0]: group_key}
        metadata["cells"] = int(len(indices))
        records.append(metadata)
        mean_rows.append(mean_vector)
        cell_indices_list.append(indices.tolist())

    if not mean_rows:
        return (
            np.zeros((0, len(selected_gene_names)), dtype=np.float32),
            pd.DataFrame(columns=group_columns + ["cells"]),
            [],
        )
    return (
        np.asarray(mean_rows, dtype=np.float32),
        pd.DataFrame(records),
        cell_indices_list,
    )


def build_pairwise_distance_rows(
    metadata: pd.DataFrame,
    deltas: np.ndarray,
    perturbation_gene: str,
    model_name: str,
    cohort: str,
) -> list[dict]:
    """Build pairwise distance rows for patient-state groups.

    Inputs:
        metadata: Group metadata.
        deltas: Response delta vectors.
        perturbation_gene: Perturbation label.
        model_name: Model label.
        cohort: Cohort label (internal / external).

    Returns:
        list[dict]: Pairwise distance rows.
    """
    rows: list[dict] = []
    if len(metadata) < 2:
        return rows
    euclidean = pdist(deltas, metric="euclidean")
    cosine = pdist(deltas, metric="cosine")
    correlation = pdist(deltas, metric="correlation")
    pair_index = 0
    for i in range(len(metadata)):
        for j in range(i + 1, len(metadata)):
            left = metadata.iloc[i]
            right = metadata.iloc[j]
            same_patient = str(left.get("patient_id", "")) == str(right.get("patient_id", ""))
            same_state = str(left.get("analysis_state", "")) == str(right.get("analysis_state", ""))
            if same_patient and not same_state:
                category = "same_patient_diff_state"
            elif (not same_patient) and same_state:
                category = "diff_patient_same_state"
            elif (not same_patient) and (not same_state):
                category = "diff_patient_diff_state"
            else:
                category = "same_patient_same_state"
            rows.append({
                "model": model_name,
                "cohort": cohort,
                "perturbation_gene": perturbation_gene,
                "left_group": "|".join(
                    str(left[c]) for c in metadata.columns if c != "cells"
                ),
                "right_group": "|".join(
                    str(right[c]) for c in metadata.columns if c != "cells"
                ),
                "category": category,
                "euclidean_distance": float(euclidean[pair_index]),
                "cosine_distance": float(cosine[pair_index]),
                "correlation_distance": float(correlation[pair_index]),
            })
            pair_index += 1
    return rows


def collect_external_structure_diagnostics(group_meta: pd.DataFrame) -> dict:
    """Summarize whether the current external cohort can support ratio analysis.

    Inputs:
        group_meta: Group metadata built on (`patient_id`, `analysis_state`).

    Returns:
        dict: Diagnostics including category-pair availability.
    """
    if group_meta.empty:
        return {
            "n_groups": 0,
            "n_patients": 0,
            "n_states": 0,
            "patients_with_ge2_states": 0,
            "pair_category_counts": {
                "same_patient_diff_state": 0,
                "diff_patient_same_state": 0,
                "diff_patient_diff_state": 0,
                "same_patient_same_state": 0,
            },
            "ratio_possible": False,
        }

    patient_state_nunique = group_meta.groupby("patient_id")["analysis_state"].nunique()
    pair_counts = {
        "same_patient_diff_state": 0,
        "diff_patient_same_state": 0,
        "diff_patient_diff_state": 0,
        "same_patient_same_state": 0,
    }
    for i in range(len(group_meta)):
        left = group_meta.iloc[i]
        for j in range(i + 1, len(group_meta)):
            right = group_meta.iloc[j]
            same_patient = str(left["patient_id"]) == str(right["patient_id"])
            same_state = str(left["analysis_state"]) == str(right["analysis_state"])
            if same_patient and (not same_state):
                pair_counts["same_patient_diff_state"] += 1
            elif (not same_patient) and same_state:
                pair_counts["diff_patient_same_state"] += 1
            elif (not same_patient) and (not same_state):
                pair_counts["diff_patient_diff_state"] += 1
            else:
                pair_counts["same_patient_same_state"] += 1

    ratio_possible = (
        pair_counts["same_patient_diff_state"] > 0
        and pair_counts["diff_patient_same_state"] > 0
    )
    return {
        "n_groups": int(len(group_meta)),
        "n_patients": int(group_meta["patient_id"].astype(str).nunique()),
        "n_states": int(group_meta["analysis_state"].astype(str).nunique()),
        "patients_with_ge2_states": int((patient_state_nunique >= 2).sum()),
        "pair_category_counts": pair_counts,
        "ratio_possible": bool(ratio_possible),
    }


def compute_generalization_ratio(
    pairwise_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Compute generalization ratio R from a pairwise distance table.

    Inputs:
        pairwise_frame: Pairwise distances with 'category' column.

    Returns:
        pd.DataFrame: Per-(model, perturbation_gene) ratio table.
    """
    categories_needed = {"same_patient_diff_state", "diff_patient_same_state"}
    available = set(pairwise_frame["category"].unique()) if "category" in pairwise_frame.columns else set()
    if not categories_needed.issubset(available):
        return pd.DataFrame(columns=[
            "model", "perturbation_gene",
            "R_euclidean", "R_cosine", "R_correlation",
        ])

    cat_means = (
        pairwise_frame[pairwise_frame["category"].isin(categories_needed)]
        .groupby(["model", "perturbation_gene", "category"])[
            ["euclidean_distance", "cosine_distance", "correlation_distance"]
        ]
        .mean()
        .reset_index()
    )

    rows: list[dict] = []
    for (model_name, pert_gene), sub in cat_means.groupby(["model", "perturbation_gene"]):
        spds = sub[sub["category"] == "same_patient_diff_state"]
        dpss = sub[sub["category"] == "diff_patient_same_state"]
        if spds.empty or dpss.empty:
            continue
        rows.append({
            "model": model_name,
            "perturbation_gene": pert_gene,
            "R_euclidean": float(spds["euclidean_distance"].iloc[0] / dpss["euclidean_distance"].iloc[0]),
            "R_cosine": float(spds["cosine_distance"].iloc[0] / dpss["cosine_distance"].iloc[0]),
            "R_correlation": float(spds["correlation_distance"].iloc[0] / dpss["correlation_distance"].iloc[0]),
        })
    return pd.DataFrame(rows)


def compute_internal_external_correlation(
    internal_path: Path,
    external_pairwise: pd.DataFrame,
) -> pd.DataFrame:
    """Compute correlation between internal and external distance structures.

    Inputs:
        internal_path: Path to internal pairwise distance CSV.
        external_pairwise: External pairwise distance DataFrame.

    Returns:
        pd.DataFrame: Correlation summary per (model, metric).
    """
    if not internal_path.exists() or internal_path.stat().st_size <= 1:
        return pd.DataFrame(columns=[
            "model", "distance_metric", "pearson_r", "spearman_r",
            "n_categories",
        ])

    internal = pd.read_csv(internal_path)
    if internal.empty or external_pairwise.empty:
        return pd.DataFrame(columns=[
            "model", "distance_metric", "pearson_r", "spearman_r",
            "n_categories",
        ])

    rows: list[dict] = []
    for model_name in sorted(set(internal["model"].unique()) & set(external_pairwise["model"].unique())):
        int_sub = internal[internal["model"] == model_name]
        ext_sub = external_pairwise[external_pairwise["model"] == model_name]

        # Compare category-level mean distances
        for dist_col, label in [
            ("euclidean_distance", "euclidean"),
            ("cosine_distance", "cosine"),
            ("correlation_distance", "correlation"),
        ]:
            int_cat = int_sub.groupby("category")[dist_col].mean()
            ext_cat = ext_sub.groupby("category")[dist_col].mean()
            common_cats = list(set(int_cat.index) & set(ext_cat.index))
            if len(common_cats) < 2:
                continue
            int_vals = int_cat[common_cats].values
            ext_vals = ext_cat[common_cats].values
            if np.std(int_vals) == 0 or np.std(ext_vals) == 0:
                pearson_r, spearman_r = 0.0, 0.0
            else:
                pearson_r = float(pearsonr(int_vals, ext_vals)[0])
                spearman_r = float(spearmanr(int_vals, ext_vals)[0])
            rows.append({
                "model": model_name,
                "distance_metric": label,
                "pearson_r": pearson_r,
                "spearman_r": spearman_r,
                "n_categories": len(common_cats),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Bootstrap on external cohort
# ---------------------------------------------------------------------------

def run_external_bootstrap(
    model: TransformerGenerator,
    group_mean_matrix: np.ndarray,
    group_meta: pd.DataFrame,
    group_cell_indices: list[list[int]],
    full_matrix: np.ndarray,
    gene_ids: np.ndarray,
    valid_perturbations: list[tuple[str, int]],
    device: torch.device,
    B: int,
    batch_size: int,
    model_name: str,
) -> tuple[list[dict], list[dict]]:
    """Run bootstrap stability on external cohort groups.

    Inputs:
        model: Loaded scGPT model.
        group_mean_matrix: Group-mean expression matrix.
        group_meta: Group metadata DataFrame.
        group_cell_indices: Per-group cell indices.
        full_matrix: Full dense expression matrix.
        gene_ids: Gene ID array.
        valid_perturbations: List of (gene_name, gene_index) tuples.
        device: Torch device.
        B: Number of bootstrap replicates.
        batch_size: Inference batch size.
        model_name: Model label.

    Returns:
        tuple: (group_stability_rows, ci_distance_rows)
    """
    n_genes = group_mean_matrix.shape[1]
    baseline = predict_group_matrix(
        model, group_mean_matrix, gene_ids, None, device, batch_size=batch_size
    )

    group_bootstrap_deltas: dict[int, list[np.ndarray]] = {}
    group_stability_rows: list[dict] = []
    ci_distance_rows: list[dict] = []

    for group_idx in range(len(group_meta)):
        group_bootstrap_deltas[group_idx] = []
        cell_indices = group_cell_indices[group_idx]
        group_matrix = full_matrix[cell_indices]
        n_cells = len(cell_indices)

        for b in range(B):
            sample_indices = np.random.choice(n_cells, size=n_cells, replace=True)
            sample_mean = group_matrix[sample_indices].mean(axis=0, keepdims=True)
            sample_baseline = predict_group_matrix(
                model, sample_mean, gene_ids, None, device, batch_size=batch_size
            )
            delta_accum = np.zeros((1, n_genes), dtype=np.float32)
            for pert_gene, pert_idx in valid_perturbations:
                sample_perturbed = predict_group_matrix(
                    model, sample_mean, gene_ids, pert_idx, device, batch_size=batch_size
                )
                delta_accum += sample_perturbed - sample_baseline
                release_memory(sample_perturbed)
            delta_accum /= max(len(valid_perturbations), 1)
            group_bootstrap_deltas[group_idx].append(delta_accum.squeeze(axis=0))
            release_memory(sample_baseline)
            if (b + 1) % 10 == 0:
                print(f"  [External Bootstrap] {model_name} group "
                      f"{group_idx+1}/{len(group_meta)} replicate {b+1}/{B}")

        deltas_array = np.asarray(group_bootstrap_deltas[group_idx])
        variance_per_gene = np.var(deltas_array, axis=0)
        mean_variance = float(np.mean(variance_per_gene))
        norms = np.linalg.norm(deltas_array, axis=1)
        ci_lower = float(np.percentile(norms, 2.5))
        ci_upper = float(np.percentile(norms, 97.5))

        meta = group_meta.iloc[group_idx]
        group_stability_rows.append({
            "model": model_name,
            "patient_id": str(meta["patient_id"]),
            "analysis_state": str(meta["analysis_state"]),
            "cells": int(meta["cells"]),
            "B": B,
            "mean_response_variance": mean_variance,
            "response_norm_ci_width": ci_upper - ci_lower,
        })
        release_memory(group_matrix)

    # Pairwise distance CIs
    n_groups = len(group_meta)
    for i in range(n_groups):
        for j in range(i + 1, n_groups):
            deltas_i = np.asarray(group_bootstrap_deltas[i])
            deltas_j = np.asarray(group_bootstrap_deltas[j])
            distances = np.linalg.norm(deltas_i - deltas_j, axis=1)
            meta_i = group_meta.iloc[i]
            meta_j = group_meta.iloc[j]
            same_patient = str(meta_i["patient_id"]) == str(meta_j["patient_id"])
            same_state = str(meta_i["analysis_state"]) == str(meta_j["analysis_state"])
            if same_patient and not same_state:
                category = "same_patient_diff_state"
            elif (not same_patient) and same_state:
                category = "diff_patient_same_state"
            elif (not same_patient) and (not same_state):
                category = "diff_patient_diff_state"
            else:
                category = "same_patient_same_state"
            ci_distance_rows.append({
                "model": model_name,
                "category": category,
                "mean_distance": float(np.mean(distances)),
                "ci_lower": float(np.percentile(distances, 2.5)),
                "ci_upper": float(np.percentile(distances, 97.5)),
                "ci_width": float(np.percentile(distances, 97.5) - np.percentile(distances, 2.5)),
            })

    release_memory(model, baseline)
    return group_stability_rows, ci_distance_rows


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_external_distance_boxplot(
    pairwise: pd.DataFrame, figure_dir: Path,
) -> None:
    """Plot distance category boxplot for external cohort.

    Inputs:
        pairwise: External pairwise distances.
        figure_dir: Directory to write figure.

    Outputs:
        None. Writes PNG figure.
    """
    if pairwise.empty:
        return
    plot_categories = [
        "same_patient_diff_state",
        "diff_patient_same_state",
        "diff_patient_diff_state",
    ]
    plot_data = pairwise[pairwise["category"].isin(plot_categories)].copy()
    if plot_data.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=plot_data, x="category", y="euclidean_distance", hue="model")
    plt.yscale("log")
    plt.title("External Cohort (GSE130756) Response Distance by Category")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(figure_dir / "external_distance_category_boxplot.png", dpi=180)
    plt.close()


def _plot_external_generalization_ratio(
    ratio_frame: pd.DataFrame, figure_dir: Path,
) -> None:
    """Plot generalization ratio comparison for external cohort.

    Inputs:
        ratio_frame: Per-perturbation R values.
        figure_dir: Directory to write figure.

    Outputs:
        None. Writes PNG figure.
    """
    if ratio_frame.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, label in zip(
        axes,
        ["R_euclidean", "R_cosine", "R_correlation"],
        ["R (Euclidean)", "R (Cosine)", "R (Correlation)"],
    ):
        sns.barplot(data=ratio_frame, x="perturbation_gene", y=metric, hue="model", ax=ax)
        ax.axhline(1.0, color="red", linestyle="--", linewidth=0.8)
        ax.set_title(label)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("R")
    fig.suptitle("External Cohort Generalization Ratio by Perturbation", fontsize=11)
    plt.tight_layout()
    plt.savefig(figure_dir / "external_generalization_ratio.png", dpi=180)
    plt.close()


def _plot_internal_external_correlation(
    corr_frame: pd.DataFrame, figure_dir: Path,
) -> None:
    """Plot internal vs external distance structure correlation.

    Inputs:
        corr_frame: Correlation summary.
        figure_dir: Directory to write figure.

    Outputs:
        None. Writes PNG figure.
    """
    if corr_frame.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.barplot(data=corr_frame, x="model", y="pearson_r", hue="distance_metric")
    plt.axhline(0.0, color="gray", linestyle="--", linewidth=0.5)
    plt.title("Internal vs External Distance Structure Correlation\n"
              "(Pearson r of category-level mean distances)")
    plt.ylabel("Pearson r")
    plt.tight_layout()
    plt.savefig(figure_dir / "internal_vs_external_correlation.png", dpi=180)
    plt.close()


# ---------------------------------------------------------------------------
# Main evaluation flow
# ---------------------------------------------------------------------------

def run_external_validation(
    config_path: Path,
    test: bool,
    B: int,
    batch_size: int,
    max_samples: int | None,
    max_cells_per_sample: int | None,
    skip_prepare: bool,
    force_prepare: bool,
    allow_cpu_fallback: bool,
    gene_limit: int = 512,
) -> dict:
    """Run the full external cohort validation pipeline.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode overrides.
        B: Bootstrap replicates for external cohort.
        batch_size: Inference batch size.
        max_samples: Maximum GSE130756 samples to load.
        max_cells_per_sample: Maximum cells per sample.
        skip_prepare: Skip data preparation if h5ad is missing.
        force_prepare: Rebuild external h5ad even if it already exists.
        allow_cpu_fallback: Whether CPU fallback is allowed when CUDA is requested.

    Returns:
        dict: External validation summary.
    """
    ensure_phase5_dirs()
    EXTERNAL_ROOT.mkdir(parents=True, exist_ok=True)
    EXTERNAL_FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    resolved = resolve_mode_config(config_path, test=test)
    set_random_seed(int(resolved["seed"]))
    device = resolve_torch_device(resolved.get("device", "cuda"), allow_cpu_fallback=allow_cpu_fallback)
    print(f"[External] Using device: {device}", flush=True)

    min_patient_state_cells = int(resolved.get("min_patient_state_cells", 100))

    # Step 1: Locate or prepare GSE130756 h5ad
    external_h5ad_path = Path(resolved.get(
        "phase4_external_h5ad",
        str(PROJECT_ROOT / "Phase_4" / "artifacts" / "data" / "GSE130756_external.annotated.h5ad"),
    ))
    if (not external_h5ad_path.exists()) or force_prepare:
        if skip_prepare:
            trigger_text = "forced rebuild requested" if force_prepare else "file missing"
            msg = (
                f"GSE130756 preparation skipped because {trigger_text}: {external_h5ad_path}\n"
                "To prepare it, run either:\n"
                "  1. python Phase_4/src/prepare_phase4_tissue_data.py --dataset GSE130756\n"
                "     python Phase_4/src/annotate_phase4_tissue.py "
                "--input-h5ad Phase_4/artifacts/data/GSE130756_external.h5ad "
                "--output-h5ad Phase_4/artifacts/data/GSE130756_external.annotated.h5ad\n"
                "  2. Re-run this script without --skip-prepare to auto-prepare.\n"
                "External validation skipped."
            )
            print(msg)
            return {"status": "skipped", "reason": "h5ad_not_found"}
        # Auto-prepare
        prepare_gse130756_h5ad(
            config_path=config_path,
            output_h5ad=external_h5ad_path,
            max_samples=max_samples,
            max_cells_per_sample=max_cells_per_sample,
            test=test,
            force_prepare=force_prepare,
        )

    # Step 2: Load external data
    print(f"[External] Loading GSE130756 from {external_h5ad_path}")
    adata = ad.read_h5ad(external_h5ad_path)
    if "analysis_state" not in adata.obs.columns:
        adata.obs["analysis_state"] = [
            infer_analysis_state(str(cl), str(ml))
            for cl, ml in zip(
                adata.obs["cell_label"].astype(str),
                adata.obs["malignancy_label"].astype(str),
            )
        ]
    print(f"[External] {adata.n_obs} cells, {adata.n_vars} genes, "
          f"{adata.obs['patient_id'].nunique()} patients")

    # Step 3: Load perturbation panel (needed for gene prioritization)
    top20_path = TABLE_ROOT / "top20_selected_perturbations.csv"
    if not top20_path.exists():
        raise FileNotFoundError(f"Top-20 perturbation list missing: {top20_path}")
    top_perturbations = pd.read_csv(top20_path)["perturbation_gene"].astype(str).tolist()
    print(f"[External] {len(top_perturbations)} perturbation targets in panel", flush=True)

    # Step 4: Gene alignment with limit (prioritize perturbation targets)
    selected_gene_names = load_phase4_selected_gene_names(
        Path(resolved["phase4_selected_genes_json"])
    )
    vocab_map = load_checkpoint_vocab(
        Path(resolved["pretrained_checkpoint_dir"]) / "vocab.json"
    )
    gene_ids_full = build_gene_id_array(selected_gene_names, vocab_map)
    keep_mask = gene_ids_full >= 0
    keep_gene_names_full = [
        gene for gene, keep in zip(selected_gene_names, keep_mask) if keep
    ]
    pert_genes_in_panel = [g for g in top_perturbations if g in keep_gene_names_full]
    non_pert_genes = [g for g in keep_gene_names_full if g not in pert_genes_in_panel]
    keep_gene_names = pert_genes_in_panel + non_pert_genes[:max(0, gene_limit - len(pert_genes_in_panel))]
    gene_ids = build_gene_id_array(keep_gene_names, vocab_map)
    print(f"[External] Gene panel: {len(keep_gene_names)} (limit={gene_limit}, "
          f"pert targets in panel: {len(pert_genes_in_panel)})", flush=True)

    perturbation_indices: list[tuple[str, int]] = []
    for pert_gene in top_perturbations:
        if pert_gene in keep_gene_names:
            perturbation_indices.append((pert_gene, keep_gene_names.index(pert_gene)))
    print(f"[External] {len(perturbation_indices)} perturbation targets mapped", flush=True)

    # Step 5: Build group means
    group_columns = ["patient_id", "analysis_state"]
    group_mean_matrix, group_meta, group_cell_indices = (
        build_group_means_with_indices(
            adata, keep_gene_names, group_columns, min_patient_state_cells
        )
    )
    print(f"[External] {len(group_meta)} valid patient-state groups")
    structure_diagnostics = collect_external_structure_diagnostics(group_meta)
    write_json(EXTERNAL_ROOT / "external_structure_diagnostics.json", structure_diagnostics)
    if not bool(structure_diagnostics["ratio_possible"]):
        print(
            "[External] WARNING: `same_patient_diff_state` and/or `diff_patient_same_state` pairs are missing. "
            "External generalization ratio may be empty for this cohort artifact.",
            flush=True,
        )

    if len(group_meta) < 2:
        print("[External] Too few groups for pairwise analysis. Exiting.")
        return {"status": "skipped", "reason": "too_few_groups"}

    full_matrix = fast_dense_matrix(adata, keep_gene_names)

    model_specs = [
        ("phase1_frozen", Path(resolved["pretrained_checkpoint_dir"]) / "best_model.pt"),
        ("phase3_perturb_finetuned", Path(resolved["phase3_checkpoint"])),
        ("phase4_tissue_adapted", Path(resolved["phase4_checkpoint"])),
    ]

    reconstruction_rows: list[dict] = []
    pairwise_rows: list[dict] = []
    bootstrap_stability_rows: list[dict] = []
    bootstrap_ci_rows: list[dict] = []

    for model_name, state_path in model_specs:
        print(f"[External] Processing model: {model_name}")
        model = build_model_from_state(
            Path(resolved["pretrained_checkpoint_dir"]), state_path, device
        )

        # 5a: Reconstruction metrics on group means (fast, avoids full-cell inference)
        pred_means = predict_group_matrix(
            model, group_mean_matrix, gene_ids, None, device, batch_size=batch_size
        )
        recon_metrics = compute_reconstruction_metrics(pred_means, group_mean_matrix)
        recon_metrics["model"] = model_name
        recon_metrics["note"] = "group_means_only"
        reconstruction_rows.append(recon_metrics)
        release_memory(pred_means)

        # 5b: Baseline and perturbed predictions for group means
        baseline = predict_group_matrix(
            model, group_mean_matrix, gene_ids, None, device, batch_size=batch_size
        )
        for pert_gene, pert_idx in perturbation_indices:
            perturbed = predict_group_matrix(
                model, group_mean_matrix, gene_ids, pert_idx, device, batch_size=batch_size
            )
            deltas = perturbed - baseline
            dist_rows = build_pairwise_distance_rows(
                group_meta, deltas, pert_gene, model_name, cohort="external"
            )
            pairwise_rows.extend(dist_rows)
            release_memory(perturbed, deltas)

        # 5c: Bootstrap
        if B > 0:
            print(f"[External] Running bootstrap with B={B} for {model_name}")
            # Need a fresh model load because we released it
            model_bs = build_model_from_state(
                Path(resolved["pretrained_checkpoint_dir"]), state_path, device
            )
            stability_rows, ci_rows = run_external_bootstrap(
                model=model_bs,
                group_mean_matrix=group_mean_matrix,
                group_meta=group_meta,
                group_cell_indices=group_cell_indices,
                full_matrix=full_matrix,
                gene_ids=gene_ids,
                valid_perturbations=perturbation_indices,
                device=device,
                B=B,
                batch_size=batch_size,
                model_name=model_name,
            )
            bootstrap_stability_rows.extend(stability_rows)
            bootstrap_ci_rows.extend(ci_rows)

        release_memory(model, baseline)

    # Step 6: Save tables
    recon_frame = pd.DataFrame(reconstruction_rows)
    recon_frame.to_csv(EXTERNAL_ROOT / "external_reconstruction_metrics.csv", index=False)

    pairwise_frame = pd.DataFrame(pairwise_rows)
    pairwise_frame.to_csv(EXTERNAL_ROOT / "external_pairwise_distances.csv", index=False)

    # Distance category summary
    if not pairwise_frame.empty and "category" in pairwise_frame.columns:
        cat_summary = (
            pairwise_frame[pairwise_frame["category"] != "same_patient_same_state"]
            .groupby(["model", "category"])[
                ["euclidean_distance", "cosine_distance", "correlation_distance"]
            ]
            .mean()
            .reset_index()
        )
    else:
        cat_summary = pd.DataFrame()
    cat_summary.to_csv(EXTERNAL_ROOT / "external_distance_category_summary.csv", index=False)

    # Generalization ratio
    ratio_frame = compute_generalization_ratio(pairwise_frame)
    ratio_frame.to_csv(EXTERNAL_ROOT / "external_generalization_ratio.csv", index=False)
    categories_present = sorted(pairwise_frame["category"].astype(str).unique().tolist()) if (not pairwise_frame.empty and "category" in pairwise_frame.columns) else []
    required_categories = {"same_patient_diff_state", "diff_patient_same_state"}
    missing_categories = sorted(list(required_categories - set(categories_present)))
    ratio_status = {
        "available": bool(not ratio_frame.empty),
        "categories_present": categories_present,
        "missing_required_categories": missing_categories,
        "reason": None,
    }
    if pairwise_frame.empty:
        ratio_status["reason"] = "no_pairwise_rows"
    elif missing_categories:
        ratio_status["reason"] = "missing_required_categories"
    elif ratio_frame.empty:
        ratio_status["reason"] = "no_valid_ratio_rows_after_groupby"
    write_json(EXTERNAL_ROOT / "external_generalization_ratio_status.json", ratio_status)

    # Internal vs external correlation
    internal_pairwise_path = TABLE_ROOT / "patient_state_pairwise_distances.csv"
    corr_frame = compute_internal_external_correlation(internal_pairwise_path, pairwise_frame)
    corr_frame.to_csv(EXTERNAL_ROOT / "internal_vs_external_structure_correlation.csv", index=False)

    # Bootstrap summary
    bs_frame = pd.DataFrame(bootstrap_stability_rows)
    bs_frame.to_csv(EXTERNAL_ROOT / "external_bootstrap_summary.csv", index=False)

    # Step 7: Generate figures
    _plot_external_distance_boxplot(pairwise_frame, EXTERNAL_FIGURE_ROOT)
    _plot_external_generalization_ratio(ratio_frame, EXTERNAL_FIGURE_ROOT)
    _plot_internal_external_correlation(corr_frame, EXTERNAL_FIGURE_ROOT)

    summary = {
        "external_h5ad": str(external_h5ad_path),
        "n_cells": int(adata.n_obs),
        "n_patients": int(adata.obs["patient_id"].nunique()),
        "n_groups": int(len(group_meta)),
        "n_perturbations": len(perturbation_indices),
        "device": str(device),
        "structure_diagnostics": structure_diagnostics,
        "generalization_ratio_status": ratio_status,
        "reconstruction_metrics": recon_frame.to_dict(orient="records"),
        "external_generalization_ratio": ratio_frame.to_dict(orient="records") if not ratio_frame.empty else [],
        "internal_external_correlation": corr_frame.to_dict(orient="records") if not corr_frame.empty else [],
    }
    write_json(EXTERNAL_ROOT / "external_validation_summary.json", summary)
    append_phase5_log(
        f"Completed external cohort validation on GSE130756. "
        f"Results under {EXTERNAL_ROOT}."
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="External cohort validation (GSE130756) for Phase 5."
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH),
        help="Phase 5 config path.",
    )
    parser.add_argument(
        "--test", default="false", choices=("true", "false"),
        help="Whether to use test-mode overrides.",
    )
    parser.add_argument(
        "--B", type=int, default=20,
        help="Number of bootstrap replicates for external cohort.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Maximum GSE130756 samples to load (for memory control).",
    )
    parser.add_argument(
        "--max-cells-per-sample", type=int, default=2000,
        help="Maximum cells per GSE130756 sample (set <=0 for no cap during prepare).",
    )
    parser.add_argument(
        "--skip-prepare", default="false", choices=("true", "false"),
        help="Skip auto-preparation if h5ad is missing.",
    )
    parser.add_argument(
        "--force-prepare", default="false", choices=("true", "false"),
        help="Force rebuilding GSE130756 h5ad even if it already exists.",
    )
    parser.add_argument(
        "--allow-cpu-fallback", default="false", choices=("true", "false"),
        help="Allow CPU fallback when config requests CUDA but CUDA is unavailable.",
    )
    parser.add_argument(
        "--gene-limit", type=int, default=512,
        help="Maximum number of genes for inference (default: 512).",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for external cohort validation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = run_external_validation(
        config_path=Path(args.config),
        test=args.test == "true",
        B=args.B,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        max_cells_per_sample=args.max_cells_per_sample,
        skip_prepare=args.skip_prepare == "true",
        force_prepare=args.force_prepare == "true",
        allow_cpu_fallback=args.allow_cpu_fallback == "true",
        gene_limit=args.gene_limit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Evaluates Phase 1, Phase 3, and Phase 4 models on the GSE130756 external AML cohort.
# - Computes reconstruction metrics, pairwise distance structure,
#   generalization ratio R, internal-vs-external correlation, and bootstrap stability.
# - Writes explicit external structure diagnostics and ratio-availability status files.
# - Auto-prepares GSE130756 h5ad from raw DGE files if not yet available.
# - Self-contained: includes its own model/data helpers to avoid modifying
#   other Phase 5 source files.
