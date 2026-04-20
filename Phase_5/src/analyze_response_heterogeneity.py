"""Analyze patient and cell-state perturbation-response heterogeneity.

Inputs:
    - Phase 5 config JSON.
    - Phase 4 annotated tissue `.h5ad`.
    - Phase 3 and Phase 4 checkpoints.
    - Top-20 perturbation list from Phase 5 retention analysis.

Outputs:
    - Patient- and patient-state-level response summary tables.
    - Pairwise distance tables.
    - Response vectors stored under `Phase_5/artifacts/predictions/`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from phase5_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained
from sklearn.metrics.pairwise import cosine_distances

from phase5_common import (
    DEFAULT_CONFIG_PATH,
    PREDICTION_ROOT,
    REPORT_ROOT,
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


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Analyze Phase 5 perturbation-response heterogeneity.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode overrides.")
    return parser.parse_args()


def build_model_from_state(pretrained_checkpoint_dir: Path, state_path: Path, device: torch.device) -> TransformerGenerator:
    """Build and load a scGPT model from a state dict.

    Inputs:
        pretrained_checkpoint_dir: Phase 1 checkpoint directory.
        state_path: State-dict path.
        device: Torch device.

    Returns:
        TransformerGenerator: Loaded model.
    """
    config = json.loads((pretrained_checkpoint_dir / "args.json").read_text(encoding="utf-8"))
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


def dense_matrix_by_gene_names(adata: ad.AnnData, selected_gene_names: list[str]) -> np.ndarray:
    """Extract a dense matrix aligned to a selected gene-name list.

    Inputs:
        adata: Input AnnData.
        selected_gene_names: Ordered selected gene-name list.

    Returns:
        np.ndarray: Dense matrix.
    """
    gene_series = adata.var["gene_name"].astype(str) if "gene_name" in adata.var.columns else adata.var_names.astype(str)
    gene_to_var_name = {}
    for var_name, gene_name in zip(adata.var_names.astype(str), gene_series.tolist()):
        gene_to_var_name.setdefault(gene_name, var_name)
    columns = []
    for gene_name in selected_gene_names:
        if gene_name in gene_to_var_name:
            vector = adata[:, [gene_to_var_name[gene_name]]].X
            if hasattr(vector, "toarray"):
                vector = vector.toarray()
            columns.append(np.asarray(vector, dtype=np.float32).reshape(adata.n_obs, 1))
        else:
            columns.append(np.zeros((adata.n_obs, 1), dtype=np.float32))
    return np.concatenate(columns, axis=1) if columns else np.zeros((adata.n_obs, 0), dtype=np.float32)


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
        values: Dense group-mean matrix.
        gene_ids: Vocabulary ID array.
        pert_gene_idx: Optional selected-gene index to flag.
        device: Torch device.

    Returns:
        np.ndarray: Predicted dense matrix.
    """
    gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
    outputs = []
    with torch.no_grad():
        for start in range(0, values.shape[0], batch_size):
            stop = min(start + batch_size, values.shape[0])
            batch_values = torch.from_numpy(values[start:stop].astype(np.float32)).to(device)
            batch_flags = torch.zeros_like(batch_values, dtype=torch.long, device=device)
            if pert_gene_idx is not None:
                batch_flags[:, pert_gene_idx] = 1
            src = gene_id_tensor.unsqueeze(0).repeat(batch_values.size(0), 1)
            padding_mask = torch.zeros_like(batch_values, dtype=torch.bool, device=device)
            output = model(src, batch_values, batch_flags, padding_mask, CLS=False, CCE=False, MVC=False, ECS=False)["mlm_output"]
            outputs.append(output.cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, values.shape[1]), dtype=np.float32)


def build_group_means(
    adata: ad.AnnData,
    selected_gene_names: list[str],
    group_columns: list[str],
    min_cells: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build group-mean expression profiles for a given grouping scheme.

    Inputs:
        adata: Tissue AnnData.
        selected_gene_names: Ordered selected gene names.
        group_columns: Grouping columns.
        min_cells: Minimum cells per group.

    Returns:
        tuple[np.ndarray, pd.DataFrame]: Group-mean matrix and group metadata.
    """
    matrix = dense_matrix_by_gene_names(adata, selected_gene_names)
    obs = adata.obs.copy()
    obs["analysis_state"] = [
        infer_analysis_state(cell_label, malignancy_label)
        for cell_label, malignancy_label in zip(obs["cell_label"].astype(str), obs["malignancy_label"].astype(str))
    ]
    group_frame = obs[group_columns].astype(str).copy()
    group_frame["row_index"] = np.arange(adata.n_obs)
    records = []
    mean_rows = []
    for group_key, frame in group_frame.groupby(group_columns):
        if len(frame) < min_cells:
            continue
        indices = frame["row_index"].to_numpy()
        mean_vector = matrix[indices].mean(axis=0)
        if isinstance(group_key, tuple):
            metadata = {column: value for column, value in zip(group_columns, group_key)}
        else:
            metadata = {group_columns[0]: group_key}
        metadata["cells"] = int(len(indices))
        records.append(metadata)
        mean_rows.append(mean_vector)
    if not mean_rows:
        return np.zeros((0, len(selected_gene_names)), dtype=np.float32), pd.DataFrame(columns=group_columns + ["cells"])
    return np.asarray(mean_rows, dtype=np.float32), pd.DataFrame(records)


def build_pairwise_distance_rows(
    metadata: pd.DataFrame,
    deltas: np.ndarray,
    perturbation_gene: str,
    model_name: str,
) -> list[dict]:
    """Build pairwise distance rows for patient-state groups.

    Inputs:
        metadata: Group metadata.
        deltas: Response delta vectors.
        perturbation_gene: Perturbation label.
        model_name: Model label.

    Returns:
        list[dict]: Pairwise distance rows.
    """
    rows = []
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
            same_patient = left.get("patient_id", "") == right.get("patient_id", "")
            same_state = left.get("analysis_state", "") == right.get("analysis_state", "")
            if same_patient and not same_state:
                category = "same_patient_diff_state"
            elif (not same_patient) and same_state:
                category = "diff_patient_same_state"
            elif (not same_patient) and (not same_state):
                category = "diff_patient_diff_state"
            else:
                category = "same_patient_same_state"
            rows.append(
                {
                    "model": model_name,
                    "perturbation_gene": perturbation_gene,
                    "left_group": "|".join(str(left[column]) for column in metadata.columns if column != "cells"),
                    "right_group": "|".join(str(right[column]) for column in metadata.columns if column != "cells"),
                    "category": category,
                    "euclidean_distance": float(euclidean[pair_index]),
                    "cosine_distance": float(cosine[pair_index]),
                    "correlation_distance": float(correlation[pair_index]),
                }
            )
            pair_index += 1
    return rows


def analyze_heterogeneity(config_path: Path, test: bool) -> dict:
    """Analyze patient and cell-state perturbation-response heterogeneity.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode overrides.

    Returns:
        dict: Heterogeneity-analysis summary.
    """
    ensure_phase5_dirs()
    resolved = resolve_mode_config(config_path, test=test)
    set_random_seed(int(resolved["seed"]))
    device = torch.device("cuda" if resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    batch_size = 64
    top20_path = TABLE_ROOT / "top20_selected_perturbations.csv"
    if not top20_path.exists():
        raise FileNotFoundError(f"Top-20 perturbation list is missing: {top20_path}")
    top_perturbations = pd.read_csv(top20_path)["perturbation_gene"].astype(str).tolist()

    adata = ad.read_h5ad(resolved["phase4_tissue_h5ad"])
    selected_gene_names = load_phase4_selected_gene_names(Path(resolved["phase4_selected_genes_json"]))
    vocab_map = load_checkpoint_vocab(Path(resolved["pretrained_checkpoint_dir"]) / "vocab.json")
    tissue_gene_names = adata.var["gene_name"].astype(str).tolist()
    tissue_gene_set = set(tissue_gene_names)
    forced_genes = [gene for gene in top_perturbations if gene in tissue_gene_set]
    if not forced_genes:
        raise ValueError("No top-20 perturbation genes are available in the Phase 4 tissue dataset.")
    keep_gene_names = forced_genes
    gene_ids = build_gene_id_array(keep_gene_names, vocab_map)
    top_perturbations = [gene for gene in top_perturbations if gene in keep_gene_names]
    patient_means, patient_meta = build_group_means(
        adata,
        keep_gene_names,
        group_columns=["patient_id"],
        min_cells=int(resolved["min_patient_cells"]),
    )
    patient_state_means, patient_state_meta = build_group_means(
        adata,
        keep_gene_names,
        group_columns=["patient_id", "analysis_state"],
        min_cells=int(resolved["min_patient_state_cells"]),
    )

    patient_norm_rows = []
    patient_state_norm_rows = []
    pairwise_rows = []
    response_vectors = {}
    model_specs = [
        ("phase3_perturb_finetuned", Path(resolved["phase3_checkpoint"])),
        ("phase4_tissue_adapted", Path(resolved["phase4_checkpoint"])),
    ]
    for model_name, state_path in model_specs:
        print(f"[Phase 5] Running heterogeneity analysis for {model_name}.")
        model = build_model_from_state(Path(resolved["pretrained_checkpoint_dir"]), state_path, device)

        if len(patient_means) > 0:
            patient_baseline = predict_group_matrix(model, patient_means, gene_ids, pert_gene_idx=None, device=device, batch_size=batch_size)
        else:
            patient_baseline = np.zeros((0, len(keep_gene_names)), dtype=np.float32)
        if len(patient_state_means) > 0:
            patient_state_baseline = predict_group_matrix(model, patient_state_means, gene_ids, pert_gene_idx=None, device=device, batch_size=batch_size)
        else:
            patient_state_baseline = np.zeros((0, len(keep_gene_names)), dtype=np.float32)

        patient_vectors = []
        patient_state_vectors = []
        patient_vector_meta = []
        patient_state_vector_meta = []
        perturbation_indices = [keep_gene_names.index(perturbation_gene) for perturbation_gene in top_perturbations]

        if len(patient_means) > 0 and top_perturbations:
            patient_blocks = []
            for gene_index in perturbation_indices:
                patient_blocks.append(predict_group_matrix(model, patient_means, gene_ids, pert_gene_idx=gene_index, device=device, batch_size=batch_size))
            for perturbation_gene, patient_perturbed in zip(top_perturbations, patient_blocks):
                patient_deltas = patient_perturbed - patient_baseline
                for row_index, delta in enumerate(patient_deltas):
                    patient_norm_rows.append(
                        {
                            "model": model_name,
                            "patient_id": str(patient_meta.iloc[row_index]["patient_id"]),
                            "cells": int(patient_meta.iloc[row_index]["cells"]),
                            "perturbation_gene": perturbation_gene,
                            "delta_l2_norm": float(np.linalg.norm(delta)),
                            "delta_mean_abs": float(np.mean(np.abs(delta))),
                        }
                    )
                    patient_vectors.append(delta)
                    patient_vector_meta.append({"model": model_name, "patient_id": str(patient_meta.iloc[row_index]["patient_id"]), "perturbation_gene": perturbation_gene})
            release_memory(*patient_blocks)

        if len(patient_state_means) > 0 and top_perturbations:
            state_blocks = []
            for gene_index in perturbation_indices:
                state_blocks.append(predict_group_matrix(model, patient_state_means, gene_ids, pert_gene_idx=gene_index, device=device, batch_size=batch_size))
            for perturbation_gene, state_perturbed in zip(top_perturbations, state_blocks):
                state_deltas = state_perturbed - patient_state_baseline
                pairwise_rows.extend(
                    build_pairwise_distance_rows(
                        patient_state_meta,
                        state_deltas,
                        perturbation_gene=perturbation_gene,
                        model_name=model_name,
                    )
                )
                for row_index, delta in enumerate(state_deltas):
                    patient_state_norm_rows.append(
                        {
                            "model": model_name,
                            "patient_id": str(patient_state_meta.iloc[row_index]["patient_id"]),
                            "analysis_state": str(patient_state_meta.iloc[row_index]["analysis_state"]),
                            "cells": int(patient_state_meta.iloc[row_index]["cells"]),
                            "perturbation_gene": perturbation_gene,
                            "delta_l2_norm": float(np.linalg.norm(delta)),
                            "delta_mean_abs": float(np.mean(np.abs(delta))),
                        }
                    )
                    patient_state_vectors.append(delta)
                    patient_state_vector_meta.append(
                        {
                            "model": model_name,
                            "patient_id": str(patient_state_meta.iloc[row_index]["patient_id"]),
                            "analysis_state": str(patient_state_meta.iloc[row_index]["analysis_state"]),
                            "perturbation_gene": perturbation_gene,
                        }
                    )
            release_memory(*state_blocks)

        response_vectors[model_name] = {
            "patient_vectors": np.asarray(patient_vectors, dtype=np.float32),
            "patient_metadata": pd.DataFrame(patient_vector_meta),
            "patient_state_vectors": np.asarray(patient_state_vectors, dtype=np.float32),
            "patient_state_metadata": pd.DataFrame(patient_state_vector_meta),
        }
        release_memory(model, patient_baseline, patient_state_baseline)

    patient_norm_frame = pd.DataFrame(patient_norm_rows)
    patient_state_norm_frame = pd.DataFrame(patient_state_norm_rows)
    pairwise_frame = pd.DataFrame(pairwise_rows)
    if pairwise_frame.empty:
        pairwise_frame = pd.DataFrame(
            columns=[
                "model",
                "perturbation_gene",
                "left_group",
                "right_group",
                "category",
                "euclidean_distance",
                "cosine_distance",
                "correlation_distance",
            ]
        )
    patient_norm_frame.to_csv(TABLE_ROOT / "patient_response_norms.csv", index=False)
    patient_state_norm_frame.to_csv(TABLE_ROOT / "patient_state_response_norms.csv", index=False)
    pairwise_frame.to_csv(TABLE_ROOT / "patient_state_pairwise_distances.csv", index=False)

    for model_name, payload in response_vectors.items():
        np.savez_compressed(
            PREDICTION_ROOT / f"{model_name}_patient_response_vectors.npz",
            vectors=payload["patient_vectors"],
        )
        payload["patient_metadata"].to_csv(PREDICTION_ROOT / f"{model_name}_patient_response_vectors.csv", index=False)
        np.savez_compressed(
            PREDICTION_ROOT / f"{model_name}_patient_state_response_vectors.npz",
            vectors=payload["patient_state_vectors"],
        )
        payload["patient_state_metadata"].to_csv(PREDICTION_ROOT / f"{model_name}_patient_state_response_vectors.csv", index=False)

    if pairwise_frame.empty:
        category_summary = pd.DataFrame(
            columns=["model", "category", "euclidean_distance", "cosine_distance", "correlation_distance"]
        )
    else:
        category_summary = (
            pairwise_frame[pairwise_frame["category"] != "same_patient_same_state"]
            .groupby(["model", "category"])[["euclidean_distance", "cosine_distance", "correlation_distance"]]
            .mean()
            .reset_index()
        )
    category_summary.to_csv(TABLE_ROOT / "pairwise_distance_category_summary.csv", index=False)

    summary = {
        "top_perturbations": top_perturbations,
        "n_patient_groups": int(len(patient_meta)),
        "n_patient_state_groups": int(len(patient_state_meta)),
        "distance_categories": category_summary.to_dict(orient="records"),
    }
    write_json(REPORT_ROOT / "heterogeneity_summary.json", summary)
    append_phase5_log("Completed Phase 5 perturbation-response heterogeneity analysis.")
    return summary


def main() -> int:
    """Entry point for Phase 5 heterogeneity analysis.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = analyze_heterogeneity(Path(args.config), test=args.test == "true")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Computes top-20 perturbation-response deltas across patient and patient-state groups.
# - Writes response-vector tables, distance summaries, and low-memory analysis artifacts.
