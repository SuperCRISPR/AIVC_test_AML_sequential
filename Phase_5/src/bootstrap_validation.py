"""Bootstrap stability validation and generalization-ratio analysis for Phase 5.

This script performs two complementary evaluations comparing the Phase 3
perturb-finetuned model against the Phase 4 tissue-adapted model:

1. Generalization ratio R = D(same_patient_diff_state) / D(diff_patient_same_state)
   computed from the existing pairwise distance table produced by
   analyze_response_heterogeneity.py.  A higher R means the model separates
   cell states more than patient identity, which is evidence of better
   cross-patient generalization.

2. Bootstrap stability: for each (patient, analysis_state) group, repeatedly
   resample cells with replacement, predict perturbation responses, and
   measure the variance of the resulting response vectors across replicates.
   Lower variance means the model is more robust to sampling noise from
   unseen patients.

Inputs:
    - Phase 5 config JSON.
    - Phase 4 annotated tissue `.h5ad`.
    - Phase 3 and Phase 4 checkpoints.
    - Existing `patient_state_pairwise_distances.csv` (for generalization ratio).
    - Existing `top20_selected_perturbations.csv` (perturbation panel).

Outputs:
    - Under `Phase_5/artifacts/bootstrap_validation/`:
        - `generalization_ratio_by_perturbation.csv`
        - `generalization_ratio_summary.csv`
        - `bootstrap_group_stability.csv`
        - `bootstrap_model_summary.csv`
        - `bootstrap_ci_pairwise_distances.csv`
        - `figures/generalization_ratio_comparison.png`
        - `figures/generalization_ratio_by_perturbation.png`
        - `figures/bootstrap_variance_comparison.png`
        - `figures/bootstrap_ci_width_comparison.png`
        - `figures/bootstrap_pairwise_distance_ci.png`
        - `bootstrap_summary.json`
"""

from __future__ import annotations

import argparse
import gc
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
from scipy.spatial.distance import pdist
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained

from phase5_common import (
    DEFAULT_CONFIG_PATH,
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

BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "bootstrap_validation"
BOOTSTRAP_FIGURE_ROOT = BOOTSTRAP_ROOT / "figures"


# ---------------------------------------------------------------------------
# Model / data helpers  (self-contained so no other Phase 5 file is modified)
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
            print("[Bootstrap] WARNING: CUDA requested but unavailable. Falling back to CPU.", flush=True)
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


# ---------------------------------------------------------------------------
# Part 1: Generalization ratio from existing pairwise distances
# ---------------------------------------------------------------------------

def compute_generalization_ratio(
    pairwise_path: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute generalization ratio R from the existing pairwise distance table.

    R = D(same_patient_diff_state) / D(diff_patient_same_state)

    Inputs:
        pairwise_path: Path to `patient_state_pairwise_distances.csv`.
        output_dir: Directory to write ratio tables.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            Per-perturbation ratio table and per-model summary table.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if not pairwise_path.exists() or pairwise_path.stat().st_size <= 1:
        empty_by = pd.DataFrame(
            columns=["model", "perturbation_gene", "R_euclidean", "R_cosine", "R_correlation"]
        )
        empty_summary = pd.DataFrame(
            columns=["model", "R_euclidean_mean", "R_euclidean_std",
                     "R_cosine_mean", "R_cosine_std",
                     "R_correlation_mean", "R_correlation_std"]
        )
        return empty_by, empty_summary

    pairwise = pd.read_csv(pairwise_path)
    categories_needed = {"same_patient_diff_state", "diff_patient_same_state"}
    available = set(pairwise["category"].unique()) if "category" in pairwise.columns else set()
    if not categories_needed.issubset(available):
        return (
            pd.DataFrame(columns=["model", "perturbation_gene", "R_euclidean", "R_cosine", "R_correlation"]),
            pd.DataFrame(columns=["model", "R_euclidean_mean", "R_euclidean_std",
                                  "R_cosine_mean", "R_cosine_std",
                                  "R_correlation_mean", "R_correlation_std"]),
        )

    cat_means = (
        pairwise[pairwise["category"].isin(categories_needed)]
        .groupby(["model", "perturbation_gene", "category"])[
            ["euclidean_distance", "cosine_distance", "correlation_distance"]
        ]
        .mean()
        .reset_index()
    )

    by_rows: list[dict] = []
    for (model_name, pert_gene), sub in cat_means.groupby(["model", "perturbation_gene"]):
        spds = sub[sub["category"] == "same_patient_diff_state"]
        dpss = sub[sub["category"] == "diff_patient_same_state"]
        if spds.empty or dpss.empty:
            continue
        by_rows.append({
            "model": model_name,
            "perturbation_gene": pert_gene,
            "R_euclidean": float(spds["euclidean_distance"].iloc[0] / dpss["euclidean_distance"].iloc[0]),
            "R_cosine": float(spds["cosine_distance"].iloc[0] / dpss["cosine_distance"].iloc[0]),
            "R_correlation": float(spds["correlation_distance"].iloc[0] / dpss["correlation_distance"].iloc[0]),
        })

    by_frame = pd.DataFrame(by_rows)
    summary_rows: list[dict] = []
    if not by_frame.empty:
        for model_name, sub in by_frame.groupby("model"):
            summary_rows.append({
                "model": model_name,
                "R_euclidean_mean": float(sub["R_euclidean"].mean()),
                "R_euclidean_std": float(sub["R_euclidean"].std()),
                "R_cosine_mean": float(sub["R_cosine"].mean()),
                "R_cosine_std": float(sub["R_cosine"].std()),
                "R_correlation_mean": float(sub["R_correlation"].mean()),
                "R_correlation_std": float(sub["R_correlation"].std()),
            })
    summary_frame = pd.DataFrame(summary_rows)

    by_frame.to_csv(output_dir / "generalization_ratio_by_perturbation.csv", index=False)
    summary_frame.to_csv(output_dir / "generalization_ratio_summary.csv", index=False)
    return by_frame, summary_frame


# ---------------------------------------------------------------------------
# Part 2: Bootstrap stability
# ---------------------------------------------------------------------------

def bootstrap_stability(
    config_path: Path,
    test: bool,
    B: int,
    batch_size: int,
    gene_limit: int,
    allow_cpu_fallback: bool,
) -> dict:
    """Run bootstrap stability analysis comparing Phase 3 and Phase 4.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode overrides.
        B: Number of bootstrap replicates.
        batch_size: Inference batch size.
        gene_limit: Maximum number of genes to use for inference.
        allow_cpu_fallback: Whether CPU fallback is allowed when CUDA is requested.

    Returns:
        dict: Bootstrap stability summary.
    """
    ensure_phase5_dirs()
    BOOTSTRAP_ROOT.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    resolved = resolve_mode_config(config_path, test=test)
    set_random_seed(int(resolved["seed"]))
    device = resolve_torch_device(resolved.get("device", "cuda"), allow_cpu_fallback=allow_cpu_fallback)
    print(f"[Bootstrap] Using device: {device}", flush=True)

    min_patient_state_cells = int(resolved.get("min_patient_state_cells", 100))

    # Load top-20 perturbation panel
    top20_path = TABLE_ROOT / "top20_selected_perturbations.csv"
    if not top20_path.exists():
        raise FileNotFoundError(f"Top-20 perturbation list missing: {top20_path}")
    top_perturbations = pd.read_csv(top20_path)["perturbation_gene"].astype(str).tolist()

    # Load tissue data
    print("[Bootstrap] Loading tissue data...", flush=True)
    adata = ad.read_h5ad(resolved["phase4_tissue_h5ad"])

    # Add analysis_state
    adata.obs["analysis_state"] = [
        infer_analysis_state(cell_label, malignancy_label)
        for cell_label, malignancy_label in zip(
            adata.obs["cell_label"].astype(str),
            adata.obs["malignancy_label"].astype(str),
        )
    ]

    # Gene alignment with limit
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

    # Prioritize perturbation targets in the gene panel, then fill up to gene_limit
    pert_genes_in_panel = [g for g in top_perturbations if g in keep_gene_names_full]
    non_pert_genes = [g for g in keep_gene_names_full if g not in pert_genes_in_panel]
    keep_gene_names = pert_genes_in_panel + non_pert_genes[: max(0, gene_limit - len(pert_genes_in_panel))]
    gene_ids = build_gene_id_array(keep_gene_names, vocab_map)
    print(f"[Bootstrap] Gene panel: {len(keep_gene_names)} (limit={gene_limit}, "
          f"pert targets in panel: {len(pert_genes_in_panel)})", flush=True)

    # Build full dense matrix (vectorized)
    print("[Bootstrap] Building dense expression matrix...", flush=True)
    matrix = fast_dense_matrix(adata, keep_gene_names)
    print(f"[Bootstrap] Dense matrix: {matrix.shape}", flush=True)

    # Build group means with cell index tracking
    group_columns = ["patient_id", "analysis_state"]
    obs = adata.obs.copy()
    # row_index = positional index into the full adata (and into `matrix`)
    obs["row_index"] = np.arange(adata.n_obs)
    max_patients = resolved.get("max_patients")
    if max_patients is not None:
        top_patients = obs["patient_id"].unique()[:int(max_patients)]
        obs = obs[obs["patient_id"].isin(top_patients)]

    group_records: list[dict] = []
    group_means: list[np.ndarray] = []
    group_cell_indices: list[np.ndarray] = []
    for group_key, frame in obs.groupby(group_columns):
        if len(frame) < min_patient_state_cells:
            continue
        indices = frame["row_index"].to_numpy()
        mean_vector = matrix[indices].mean(axis=0)
        if isinstance(group_key, tuple):
            metadata = {col: val for col, val in zip(group_columns, group_key)}
        else:
            metadata = {group_columns[0]: group_key}
        metadata["cells"] = int(len(indices))
        group_records.append(metadata)
        group_means.append(mean_vector)
        group_cell_indices.append(indices)

    if not group_means:
        print("[Bootstrap] No valid patient-state groups found. Skipping.")
        return {"status": "skipped", "reason": "no_valid_groups"}

    group_meta = pd.DataFrame(group_records)
    group_mean_matrix = np.asarray(group_means, dtype=np.float32)
    print(f"[Bootstrap] {len(group_meta)} valid patient-state groups, "
          f"B={B}", flush=True)

    # Map perturbation genes to index in the truncated keep_gene_names
    perturbation_indices: list[tuple[str, int]] = []
    for pert_gene in top_perturbations:
        if pert_gene in keep_gene_names:
            perturbation_indices.append((pert_gene, keep_gene_names.index(pert_gene)))
    print(f"[Bootstrap] {len(perturbation_indices)} perturbation targets "
          f"mapped to gene panel", flush=True)

    model_specs = [
        ("phase3_perturb_finetuned", Path(resolved["phase3_checkpoint"])),
        ("phase4_tissue_adapted", Path(resolved["phase4_checkpoint"])),
    ]

    all_group_stability: list[dict] = []
    all_model_summaries: list[dict] = []
    all_ci_distances: list[dict] = []

    for model_name, state_path in model_specs:
        print(f"[Bootstrap] Loading model: {model_name}", flush=True)
        model = build_model_from_state(
            Path(resolved["pretrained_checkpoint_dir"]), state_path, device
        )

        # Compute baseline (unperturbed) for each group
        baseline = predict_group_matrix(
            model, group_mean_matrix, gene_ids, None, device, batch_size=batch_size
        )

        # Bootstrap loop
        group_bootstrap_deltas: dict[int, list[np.ndarray]] = {}

        for group_idx in range(len(group_meta)):
            group_bootstrap_deltas[group_idx] = []
            cell_indices = group_cell_indices[group_idx]
            group_matrix = matrix[cell_indices]
            n_cells = len(cell_indices)
            meta = group_meta.iloc[group_idx]

            for b in range(B):
                # Resample with replacement
                sample_indices = np.random.choice(n_cells, size=n_cells, replace=True)
                sample_mean = group_matrix[sample_indices].mean(axis=0, keepdims=True)

                # Predict baseline for this bootstrap sample
                sample_baseline = predict_group_matrix(
                    model, sample_mean, gene_ids, None, device, batch_size=batch_size
                )

                # Predict perturbed for each valid perturbation and accumulate delta
                group_delta_accum = np.zeros((1, len(keep_gene_names)), dtype=np.float32)
                for pert_gene, pert_idx in perturbation_indices:
                    sample_perturbed = predict_group_matrix(
                        model, sample_mean, gene_ids, pert_idx, device, batch_size=batch_size
                    )
                    delta = sample_perturbed - sample_baseline
                    group_delta_accum += delta
                    release_memory(sample_perturbed, delta)

                # Average delta across perturbations
                group_delta_accum /= max(len(perturbation_indices), 1)
                group_bootstrap_deltas[group_idx].append(group_delta_accum.squeeze(axis=0))
                release_memory(sample_baseline)

            print(f"  [Bootstrap] {model_name} group {group_idx+1}/{len(group_meta)} "
                  f"({meta['patient_id']}|{meta['analysis_state']}) done", flush=True)

        # Compute stability metrics per group
        for group_idx in range(len(group_meta)):
            deltas_array = np.asarray(group_bootstrap_deltas[group_idx])
            variance_per_gene = np.var(deltas_array, axis=0)
            mean_variance = float(np.mean(variance_per_gene))
            norms = np.linalg.norm(deltas_array, axis=1)
            ci_lower = float(np.percentile(norms, 2.5))
            ci_upper = float(np.percentile(norms, 97.5))
            ci_width = ci_upper - ci_lower

            meta = group_meta.iloc[group_idx]
            all_group_stability.append({
                "model": model_name,
                "patient_id": str(meta["patient_id"]),
                "analysis_state": str(meta["analysis_state"]),
                "cells": int(meta["cells"]),
                "B": B,
                "mean_response_variance": mean_variance,
                "response_norm_mean": float(np.mean(norms)),
                "response_norm_std": float(np.std(norms)),
                "response_norm_ci_lower": ci_lower,
                "response_norm_ci_upper": ci_upper,
                "response_norm_ci_width": ci_width,
            })

        # Model-level aggregate
        stability_frame = pd.DataFrame(all_group_stability)
        model_stability = stability_frame[stability_frame["model"] == model_name]
        all_model_summaries.append({
            "model": model_name,
            "n_groups": int(len(model_stability)),
            "mean_variance": float(model_stability["mean_response_variance"].mean()),
            "mean_ci_width": float(model_stability["response_norm_ci_width"].mean()),
            "mean_norm": float(model_stability["response_norm_mean"].mean()),
        })

        # Pairwise distance CI between groups
        print(f"[Bootstrap] Computing pairwise distance CIs for {model_name}", flush=True)
        n_groups = len(group_meta)
        for i in range(n_groups):
            for j in range(i + 1, n_groups):
                deltas_i = np.asarray(group_bootstrap_deltas[i])
                deltas_j = np.asarray(group_bootstrap_deltas[j])
                distances = np.linalg.norm(deltas_i - deltas_j, axis=1)
                ci_lower = float(np.percentile(distances, 2.5))
                ci_upper = float(np.percentile(distances, 97.5))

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

                all_ci_distances.append({
                    "model": model_name,
                    "left_group": f"{meta_i['patient_id']}|{meta_i['analysis_state']}",
                    "right_group": f"{meta_j['patient_id']}|{meta_j['analysis_state']}",
                    "category": category,
                    "mean_distance": float(np.mean(distances)),
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "ci_width": ci_upper - ci_lower,
                })

        release_memory(model, baseline)
        print(f"[Bootstrap] Finished {model_name}", flush=True)

    # Save tables
    group_stability_frame = pd.DataFrame(all_group_stability)
    model_summary_frame = pd.DataFrame(all_model_summaries)
    ci_distance_frame = pd.DataFrame(all_ci_distances)

    group_stability_frame.to_csv(BOOTSTRAP_ROOT / "bootstrap_group_stability.csv", index=False)
    model_summary_frame.to_csv(BOOTSTRAP_ROOT / "bootstrap_model_summary.csv", index=False)
    ci_distance_frame.to_csv(BOOTSTRAP_ROOT / "bootstrap_ci_pairwise_distances.csv", index=False)

    # Generate figures
    _plot_generalization_ratio(BOOTSTRAP_ROOT, BOOTSTRAP_FIGURE_ROOT)
    _plot_bootstrap_stability(
        group_stability_frame, model_summary_frame, ci_distance_frame,
        BOOTSTRAP_FIGURE_ROOT,
    )

    summary = {
        "B": B,
        "gene_limit": gene_limit,
        "n_groups": int(len(group_meta)),
        "n_perturbations": len(perturbation_indices),
        "model_summaries": all_model_summaries,
    }
    write_json(BOOTSTRAP_ROOT / "bootstrap_summary.json", summary)
    append_phase5_log(
        f"Completed bootstrap stability validation with B={B}, gene_limit={gene_limit}. "
        f"Results under {BOOTSTRAP_ROOT}."
    )
    return summary


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_generalization_ratio(output_dir: Path, figure_dir: Path) -> None:
    """Plot generalization ratio comparison from saved ratio tables.

    Inputs:
        output_dir: Directory containing ratio CSVs.
        figure_dir: Directory to write figures.

    Outputs:
        None. Writes PNG figures.
    """
    by_path = output_dir / "generalization_ratio_by_perturbation.csv"
    summary_path = output_dir / "generalization_ratio_summary.csv"
    if not by_path.exists():
        return
    by_frame = pd.read_csv(by_path)
    summary_frame = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    if not summary_frame.empty:
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, metric, label in zip(
            axes,
            ["R_euclidean_mean", "R_cosine_mean", "R_correlation_mean"],
            ["R (Euclidean)", "R (Cosine)", "R (Correlation)"],
        ):
            sns.barplot(data=summary_frame, x="model", y=metric, ax=ax)
            ax.axhline(1.0, color="red", linestyle="--", linewidth=0.8, label="R=1")
            ax.set_title(label)
            ax.set_ylabel("R")
            ax.legend(fontsize=8)
        fig.suptitle("Generalization Ratio: Phase 3 vs Phase 4\n"
                     "R > 1 → state differences dominate patient differences", fontsize=11)
        plt.tight_layout()
        figure_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(figure_dir / "generalization_ratio_comparison.png", dpi=180)
        plt.close()

    if not by_frame.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for ax, metric, label in zip(
            axes,
            ["R_euclidean", "R_cosine", "R_correlation"],
            ["R (Euclidean)", "R (Cosine)", "R (Correlation)"],
        ):
            sns.barplot(data=by_frame, x="perturbation_gene", y=metric, hue="model", ax=ax)
            ax.axhline(1.0, color="red", linestyle="--", linewidth=0.8)
            ax.set_title(label)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("R")
        fig.suptitle("Generalization Ratio by Perturbation Target", fontsize=11)
        plt.tight_layout()
        plt.savefig(figure_dir / "generalization_ratio_by_perturbation.png", dpi=180)
        plt.close()


def _plot_bootstrap_stability(
    group_frame: pd.DataFrame,
    model_frame: pd.DataFrame,
    ci_frame: pd.DataFrame,
    figure_dir: Path,
) -> None:
    """Plot bootstrap stability comparison figures.

    Inputs:
        group_frame: Per-group stability metrics.
        model_frame: Per-model aggregate stability.
        ci_frame: Pairwise distance CIs.
        figure_dir: Directory to write figures.

    Outputs:
        None. Writes PNG figures.
    """
    figure_dir.mkdir(parents=True, exist_ok=True)
    if group_frame.empty:
        return

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=group_frame, x="model", y="mean_response_variance")
    sns.stripplot(data=group_frame, x="model", y="mean_response_variance",
                  color="black", alpha=0.4, size=3)
    plt.title("Within-Group Response Variance\n(lower = more stable)")
    plt.ylabel("Mean Response Variance")
    plt.tight_layout()
    plt.savefig(figure_dir / "bootstrap_variance_comparison.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=group_frame, x="model", y="response_norm_ci_width")
    sns.stripplot(data=group_frame, x="model", y="response_norm_ci_width",
                  color="black", alpha=0.4, size=3)
    plt.title("95% CI Width of Response Norm\n(narrower = more stable)")
    plt.ylabel("CI Width (97.5th - 2.5th percentile)")
    plt.tight_layout()
    plt.savefig(figure_dir / "bootstrap_ci_width_comparison.png", dpi=180)
    plt.close()

    if not ci_frame.empty and "category" in ci_frame.columns:
        plot_categories = ["same_patient_diff_state", "diff_patient_same_state", "diff_patient_diff_state"]
        ci_plot = ci_frame[ci_frame["category"].isin(plot_categories)].copy()
        if not ci_plot.empty:
            plt.figure(figsize=(10, 6))
            sns.boxplot(data=ci_plot, x="category", y="ci_width", hue="model")
            plt.title("Pairwise Distance 95% CI Width by Category\n(narrower = more stable)")
            plt.ylabel("CI Width")
            plt.xticks(rotation=20, ha="right")
            plt.tight_layout()
            plt.savefig(figure_dir / "bootstrap_pairwise_distance_ci.png", dpi=180)
            plt.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Bootstrap stability validation and generalization-ratio analysis."
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"),
                        help="Whether to use test-mode overrides.")
    parser.add_argument("--B", type=int, default=50, help="Number of bootstrap replicates per group.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--gene-limit", type=int, default=512,
                        help="Maximum number of genes for inference (default: 512).")
    parser.add_argument(
        "--allow-cpu-fallback", default="false", choices=("true", "false"),
        help="Allow CPU fallback when config requests CUDA but CUDA is unavailable.",
    )
    return parser.parse_args()


def main() -> int:
    """Entry point for bootstrap stability validation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    config_path = Path(args.config)
    test = args.test == "true"

    # Part 1: Generalization ratio (no model loading needed)
    print("[Bootstrap] Part 1: Computing generalization ratio from existing distances...", flush=True)
    pairwise_path = TABLE_ROOT / "patient_state_pairwise_distances.csv"
    if not pairwise_path.exists():
        raise FileNotFoundError(
            f"Missing prerequisite file: {pairwise_path}. "
            "Run `python ./Phase_5/src/analyze_response_heterogeneity.py` first."
        )
    ratio_by_frame, _ = compute_generalization_ratio(
        pairwise_path=pairwise_path,
        output_dir=BOOTSTRAP_ROOT,
    )
    print("[Bootstrap] Generalization ratio tables written.", flush=True)
    if ratio_by_frame.empty:
        print(
            "[Bootstrap] WARNING: Generalization ratio table is empty. "
            "Check whether both `same_patient_diff_state` and `diff_patient_same_state` categories exist.",
            flush=True,
        )

    # Part 2: Bootstrap stability (requires model loading)
    print(f"[Bootstrap] Part 2: Running bootstrap stability with B={args.B}, "
          f"gene_limit={args.gene_limit}...", flush=True)
    summary = bootstrap_stability(
        config_path=config_path,
        test=test,
        B=args.B,
        batch_size=args.batch_size,
        gene_limit=args.gene_limit,
        allow_cpu_fallback=args.allow_cpu_fallback == "true",
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Computes generalization ratio R from existing pairwise distance data.
# - Runs bootstrap resampling to measure prediction stability per group.
# - Uses gene_limit (default 512) for efficient inference.
# - Enforces CUDA execution by default when config requests CUDA, with optional CPU fallback.
# - Outputs ratio tables, stability tables, CI tables, and comparison figures
#   under Phase_5/artifacts/bootstrap_validation/.
# - Self-contained: includes its own model/data helpers to avoid modifying
#   other Phase 5 source files.
