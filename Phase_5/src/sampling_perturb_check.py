"""Run a sampling-based perturbation check on selected patient tissue cells.

Inputs:
    - Phase 5 config JSON.
    - Phase 4 final tissue-adapted checkpoint.
    - Phase 4 annotated tissue `AnnData`.
    - Phase 3 perturbation dataset for candidate perturbation targets.

Outputs:
    - Sampled cell metadata.
    - Ranked perturbation candidates and selected top-20 perturbation panel.
    - Selected top-100 response genes.
    - Raw and clustered 3D log2FC tensor.
    - Cluster orders for cells, perturbations, and response genes.
    - Heatmap for the strongest perturbation with patient and cell-type annotations.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from phase5_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.cluster.hierarchy import leaves_list, linkage
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained

from phase5_common import (
    DEFAULT_CONFIG_PATH,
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


DEFAULT_PATIENTS = ["MUTZ3", "AML997", "AML328", "AML707B", "BM4", "AML475"]


def is_ribosomal_gene(gene_name: str) -> bool:
    """Check whether a gene name belongs to a ribosomal-like family.

    Inputs:
        gene_name: Gene symbol.

    Returns:
        bool: Whether the gene should be excluded as ribosomal noise.
    """
    token = str(gene_name).upper()
    return token.startswith(("RPL", "RPS", "MRPL", "MRPS"))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Run a sampling-based perturbation check.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--patients", default=",".join(DEFAULT_PATIENTS), help="Comma-separated patient IDs to sample from.")
    parser.add_argument("--sample-size", type=int, default=5000, help="Number of cells to sample from the selected patients.")
    parser.add_argument("--panel-size", type=int, default=20, help="Number of strongest perturbation genes to keep.")
    parser.add_argument("--response-genes", type=int, default=100, help="Number of strongest response genes to keep.")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    parser.add_argument("--eps", type=float, default=1e-6, help="Numerical epsilon used for log2FC computation.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override.")
    parser.add_argument("--output-dir", default="Phase_5/artifacts/sampling_perturb_check", help="Output directory.")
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
        np.ndarray: Dense matrix of shape `(cells, selected_genes)`.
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


def predict_with_perturbation(
    model: TransformerGenerator,
    values: np.ndarray,
    gene_ids: np.ndarray,
    pert_gene_idx: int | None,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Run perturbation-conditioned prediction in serial batches.

    Inputs:
        model: Loaded scGPT model.
        values: Dense expression matrix.
        gene_ids: Vocabulary ID array.
        pert_gene_idx: Optional perturbation-gene index in the selected-gene list.
        device: Torch device.
        batch_size: Inference batch size.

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


def candidate_perturbation_genes(
    phase3_h5ad: Path,
    tissue_gene_names: set[str],
    vocab: dict[str, int],
) -> pd.Series:
    """Build the candidate perturbation-gene series from the Phase 3 dataset.

    Inputs:
        phase3_h5ad: Phase 3 compact perturbation h5ad path.
        tissue_gene_names: Gene symbols available in the Phase 4 tissue dataset.
        vocab: scGPT vocabulary mapping.

    Returns:
        pd.Series: Candidate gene counts sorted descending.
    """
    adata = ad.read_h5ad(phase3_h5ad, backed="r")
    counts = adata.obs["perturbation_gene"].astype(str).value_counts()
    single = counts[
        counts.index.map(
            lambda gene: (
                ("|" not in gene)
                and gene not in {"none", "control"}
                and gene in tissue_gene_names
                and gene in vocab
                and not is_ribosomal_gene(gene)
            )
        )
    ]
    adata.file.close()
    return single


def hierarchical_order(matrix: np.ndarray) -> np.ndarray:
    """Compute a hierarchical-clustering leaf order.

    Inputs:
        matrix: 2D feature matrix.

    Returns:
        np.ndarray: Ordered index array.
    """
    if matrix.shape[0] <= 1:
        return np.arange(matrix.shape[0], dtype=int)
    linkage_matrix = linkage(matrix, method="average", metric="euclidean")
    return leaves_list(linkage_matrix)


def build_annotation_colors(values: list[str], palette: str) -> tuple[list[tuple[float, float, float]], dict[str, tuple[float, float, float]]]:
    """Build color assignments for a categorical annotation.

    Inputs:
        values: Ordered categorical values.
        palette: Seaborn palette name.

    Returns:
        tuple[list[color], dict]: Ordered colors and label-to-color mapping.
    """
    unique_values = sorted(set(values))
    colors = sns.color_palette(palette, n_colors=max(len(unique_values), 3))
    mapping = {value: colors[index] for index, value in enumerate(unique_values)}
    ordered_colors = [mapping[value] for value in values]
    return ordered_colors, mapping


def draw_strongest_perturbation_heatmap(
    matrix: np.ndarray,
    response_gene_names: list[str],
    cell_ids: list[str],
    patient_ids: list[str],
    cell_labels: list[str],
    strongest_gene: str,
    output_path: Path,
) -> None:
    """Draw a heatmap for the strongest perturbation slice.

    Inputs:
        matrix: 2D matrix of shape `(response_genes, cells)`.
        response_gene_names: Ordered response genes.
        cell_ids: Ordered sampled cell IDs.
        patient_ids: Ordered patient IDs.
        cell_labels: Ordered cell labels.
        strongest_gene: Perturbation gene shown in this slice.
        output_path: Output PNG path.

    Outputs:
        None. Writes the figure file.
    """
    patient_colors, patient_map = build_annotation_colors(patient_ids, palette="tab20")
    celltype_colors, celltype_map = build_annotation_colors(cell_labels, palette="Set2")

    patient_strip = np.array(patient_colors, dtype=float).reshape(1, len(cell_ids), 3)
    celltype_strip = np.array(celltype_colors, dtype=float).reshape(1, len(cell_ids), 3)

    fig = plt.figure(figsize=(30, 14))
    gs = gridspec.GridSpec(
        nrows=3,
        ncols=1,
        height_ratios=[0.3, 0.3, 8.0],
        hspace=0.08,
    )
    ax_patient = fig.add_subplot(gs[0])
    ax_celltype = fig.add_subplot(gs[1])
    ax_heatmap = fig.add_subplot(gs[2])

    ax_patient.imshow(patient_strip, aspect="auto")
    ax_patient.set_yticks([0])
    ax_patient.set_yticklabels(["patient_id"])
    ax_patient.set_xticks([])

    ax_celltype.imshow(celltype_strip, aspect="auto")
    ax_celltype.set_yticks([0])
    ax_celltype.set_yticklabels(["cell_label"])
    ax_celltype.set_xticks([])

    sns.heatmap(
        matrix,
        cmap="RdBu_r",
        center=0.0,
        xticklabels=False,
        yticklabels=response_gene_names,
        ax=ax_heatmap,
    )
    ax_heatmap.set_xlabel("Sampled Cells")
    ax_heatmap.set_ylabel("Top Response Genes")
    ax_heatmap.set_title(
        f"Strongest Perturbation Slice: {strongest_gene}\n"
        "Top annotation bars align to cell columns: first bar = patient_id, second bar = cell_label"
    )

    patient_handles = [plt.Line2D([0], [0], marker="s", color=color, linestyle="", markersize=8, label=label) for label, color in patient_map.items()]
    celltype_handles = [plt.Line2D([0], [0], marker="s", color=color, linestyle="", markersize=8, label=label) for label, color in celltype_map.items()]

    legend_left = ax_heatmap.legend(
        handles=patient_handles,
        title="patient_id",
        bbox_to_anchor=(-0.35, 1.0),
        loc="upper left",
        borderaxespad=0,
        fontsize=7,
        title_fontsize=8,
    )
    ax_heatmap.add_artist(legend_left)
    ax_heatmap.legend(
        handles=celltype_handles,
        title="cell_label",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0,
        fontsize=7,
        title_fontsize=8,
    )

    plt.subplots_adjust(left=0.18, right=0.82, top=0.94, bottom=0.06)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    """Entry point for the sampling-based perturbation check.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    ensure_phase5_dirs()
    resolved = resolve_mode_config(Path(args.config), test=False)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed if args.seed is not None else resolved["seed"])
    set_random_seed(seed)

    patients = [token.strip() for token in args.patients.split(",") if token.strip()]
    device = torch.device("cuda" if resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")

    tissue_h5ad = Path(resolved["phase4_tissue_h5ad"])
    phase3_h5ad = Path(resolved["phase3_data_h5ad"])
    pretrained_checkpoint_dir = Path(resolved["pretrained_checkpoint_dir"])
    phase4_checkpoint = Path(resolved["phase4_checkpoint"])
    print(f"[Phase 5] Loading annotated tissue dataset from {tissue_h5ad}")
    tissue_adata = ad.read_h5ad(tissue_h5ad)
    selected_gene_names = load_phase4_selected_gene_names(Path(resolved["phase4_selected_genes_json"]))
    vocab_map = load_checkpoint_vocab(pretrained_checkpoint_dir / "vocab.json")
    tissue_gene_names = set(tissue_adata.var["gene_name"].astype(str).tolist())

    candidate_counts = candidate_perturbation_genes(phase3_h5ad, tissue_gene_names, vocab_map)
    if candidate_counts.empty:
        raise ValueError("No candidate single-gene perturbation targets overlap with the tissue dataset and scGPT vocabulary.")

    candidate_genes = candidate_counts.index.astype(str).tolist()
    if len(candidate_genes) < int(args.panel_size):
        print(
            f"[Phase 5] Warning: only {len(candidate_genes)} perturbation genes satisfy "
            "single-gene, tissue-overlap, vocab-overlap, and non-ribosomal filtering."
        )

    base_gene_ids = build_gene_id_array(selected_gene_names, vocab_map)
    background_genes = [
        gene
        for gene, gene_id in zip(selected_gene_names, base_gene_ids)
        if gene_id >= 0 and gene in tissue_gene_names and gene not in candidate_genes
    ]
    keep_gene_names = candidate_genes + background_genes
    gene_ids = build_gene_id_array(keep_gene_names, vocab_map)

    candidate_mask = tissue_adata.obs["patient_id"].astype(str).isin(patients)
    candidate_adata = tissue_adata[candidate_mask].copy()
    if candidate_adata.n_obs < args.sample_size:
        raise ValueError(f"Requested {args.sample_size} cells but only {candidate_adata.n_obs} are available for {patients}.")

    sampled_indices = np.random.choice(candidate_adata.n_obs, size=args.sample_size, replace=False)
    sampled_indices.sort()
    sampled_adata = candidate_adata[sampled_indices].copy()
    sampled_values = dense_matrix_by_gene_names(sampled_adata, keep_gene_names)
    sampled_values = np.clip(sampled_values.astype(np.float32), a_min=0.0, a_max=None)
    sampled_metadata = pd.DataFrame(
        {
            "cell_id": sampled_adata.obs_names.astype(str),
            "patient_id": sampled_adata.obs["patient_id"].astype(str).tolist(),
            "cell_label": sampled_adata.obs["cell_label"].astype(str).tolist(),
            "analysis_state": [
                infer_analysis_state(cell_label, malignancy_label)
                for cell_label, malignancy_label in zip(sampled_adata.obs["cell_label"].astype(str), sampled_adata.obs["malignancy_label"].astype(str))
            ],
        }
    )
    sampled_metadata.to_csv(output_dir / "sampled_cells.csv", index=False)

    model = build_model_from_state(pretrained_checkpoint_dir, phase4_checkpoint, device)
    mean_vector = sampled_values.mean(axis=0, keepdims=True)
    mean_log2 = np.log2(mean_vector + args.eps)
    candidate_rows = []
    for gene_name, cells in candidate_counts.items():
        pert_idx = keep_gene_names.index(gene_name)
        perturbed_mean = predict_with_perturbation(model, mean_vector, gene_ids, pert_idx, device, batch_size=1)
        perturbed_mean = np.clip(perturbed_mean, a_min=0.0, a_max=None)
        log2fc = np.log2(perturbed_mean + args.eps) - mean_log2
        candidate_rows.append(
            {
                "perturbation_gene": gene_name,
                "phase3_cells": int(cells),
                "mean_abs_log2fc": float(np.mean(np.abs(log2fc))),
                "l2_norm_log2fc": float(np.linalg.norm(log2fc)),
            }
        )
        release_memory(perturbed_mean, log2fc)
    candidate_frame = pd.DataFrame(candidate_rows).sort_values("mean_abs_log2fc", ascending=False)
    candidate_frame.to_csv(output_dir / "candidate_perturbation_scores.csv", index=False)
    candidate_frame = candidate_frame[~candidate_frame["perturbation_gene"].map(is_ribosomal_gene)].copy()
    top_panel = candidate_frame.head(int(args.panel_size))["perturbation_gene"].astype(str).tolist()
    if len(top_panel) == 0:
        raise ValueError("The final perturbation panel is empty after candidate scoring and ribosomal-gene filtering.")
    pd.DataFrame({"perturbation_gene": top_panel}).to_csv(output_dir / "panel_top20.csv", index=False)

    baseline_log2 = np.log2(sampled_values + args.eps)
    agg_abs = np.zeros(len(keep_gene_names), dtype=np.float64)
    for perturbation_gene in top_panel:
        pert_idx = keep_gene_names.index(perturbation_gene)
        predicted = predict_with_perturbation(model, sampled_values, gene_ids, pert_idx, device, batch_size=args.batch_size)
        predicted = np.clip(predicted, a_min=0.0, a_max=None)
        log2fc = np.log2(predicted + args.eps) - baseline_log2
        agg_abs += np.abs(log2fc).sum(axis=0)
        release_memory(predicted, log2fc)

    agg_abs /= float(sampled_values.shape[0] * len(top_panel))
    valid_response_idx = np.asarray([not is_ribosomal_gene(gene) for gene in keep_gene_names], dtype=bool)
    ranking_scores = agg_abs.copy()
    ranking_scores[~valid_response_idx] = -np.inf
    top_response_idx = np.argsort(-ranking_scores)[: int(args.response_genes)]
    top_response_genes = [keep_gene_names[index] for index in top_response_idx]
    pd.DataFrame({"response_gene": top_response_genes, "mean_abs_log2fc": agg_abs[top_response_idx]}).to_csv(
        output_dir / "response_genes_top100.csv",
        index=False,
    )

    tensor = np.zeros((sampled_values.shape[0], len(top_panel), len(top_response_idx)), dtype=np.float32)
    panel_scores = []
    for perturb_index, perturbation_gene in enumerate(top_panel):
        pert_idx = keep_gene_names.index(perturbation_gene)
        predicted = predict_with_perturbation(model, sampled_values, gene_ids, pert_idx, device, batch_size=args.batch_size)
        predicted = np.clip(predicted, a_min=0.0, a_max=None)
        log2fc = np.log2(predicted + args.eps) - baseline_log2
        tensor[:, perturb_index, :] = log2fc[:, top_response_idx]
        panel_scores.append(float(np.mean(np.abs(tensor[:, perturb_index, :]))))
        release_memory(predicted, log2fc)

    np.savez_compressed(
        output_dir / "raw_tensor.npz",
        tensor=tensor,
        cell_ids=sampled_metadata["cell_id"].astype(str).to_numpy(),
        patient_ids=sampled_metadata["patient_id"].astype(str).to_numpy(),
        cell_labels=sampled_metadata["cell_label"].astype(str).to_numpy(),
        panel_genes=np.asarray(top_panel, dtype=object),
        response_genes=np.asarray(top_response_genes, dtype=object),
    )

    cell_features = tensor.reshape(tensor.shape[0], tensor.shape[1] * tensor.shape[2])
    perturb_features = np.transpose(tensor, (1, 0, 2)).reshape(tensor.shape[1], tensor.shape[0] * tensor.shape[2])
    response_features = np.transpose(tensor, (2, 0, 1)).reshape(tensor.shape[2], tensor.shape[0] * tensor.shape[1])

    cell_order = hierarchical_order(cell_features)
    perturb_order = hierarchical_order(perturb_features)
    response_order = hierarchical_order(response_features)
    ordered_tensor = tensor[cell_order][:, perturb_order][:, :, response_order]

    strongest_ordered_idx = int(np.argmax(np.asarray(panel_scores)[perturb_order]))
    strongest_gene = top_panel[perturb_order[strongest_ordered_idx]]

    write_json(
        output_dir / "cluster_orders.json",
        {
            "cell_order": cell_order.tolist(),
            "perturb_order": perturb_order.tolist(),
            "response_order": response_order.tolist(),
            "strongest_gene": strongest_gene,
        },
    )

    np.savez_compressed(
        output_dir / "clustered_tensor.npz",
        tensor=ordered_tensor,
        cell_ids=sampled_metadata["cell_id"].astype(str).to_numpy()[cell_order],
        patient_ids=sampled_metadata["patient_id"].astype(str).to_numpy()[cell_order],
        cell_labels=sampled_metadata["cell_label"].astype(str).to_numpy()[cell_order],
        panel_genes=np.asarray([top_panel[index] for index in perturb_order], dtype=object),
        response_genes=np.asarray([top_response_genes[index] for index in response_order], dtype=object),
    )

    strongest_slice = ordered_tensor[:, strongest_ordered_idx, :].T
    draw_strongest_perturbation_heatmap(
        matrix=strongest_slice,
        response_gene_names=[top_response_genes[index] for index in response_order],
        cell_ids=sampled_metadata["cell_id"].astype(str).to_numpy()[cell_order].tolist(),
        patient_ids=sampled_metadata["patient_id"].astype(str).to_numpy()[cell_order].tolist(),
        cell_labels=sampled_metadata["cell_label"].astype(str).to_numpy()[cell_order].tolist(),
        strongest_gene=strongest_gene,
        output_path=output_dir / "strongest_perturbation_heatmap.png",
    )

    summary = {
        "patients": patients,
        "sample_size": int(args.sample_size),
        "candidate_genes": int(len(candidate_frame)),
        "panel_size": int(len(top_panel)),
        "response_genes": int(len(top_response_genes)),
        "strongest_gene": strongest_gene,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "summary.json", summary)
    append_phase5_log(f"Implemented sampling-based perturbation check outputs under {output_dir}.")
    print(f"[Phase 5] Wrote sampling perturbation check artifacts to {output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Builds a 5000 x 20 x 100-style sampling perturbation check tensor from the Phase 4 model.
# - Saves sampled metadata, perturbation panel, top response genes, clustered tensors, and a heatmap for the strongest perturbation.
