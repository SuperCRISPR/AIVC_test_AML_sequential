"""Evaluate cross-stage models on the Phase 4 tissue task.

Inputs:
    - Phase 5 config JSON.
    - Phase 4 annotated tissue `.h5ad`.
    - Phase 1, Phase 3, and Phase 4 model checkpoints.

Outputs:
    - Cross-stage tissue metrics CSV/JSON.
    - Cross-stage patient metrics CSV.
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
from scipy.stats import pearsonr
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained

from phase5_common import (
    DEFAULT_CONFIG_PATH,
    METRIC_ROOT,
    REPORT_ROOT,
    TABLE_ROOT,
    append_phase5_log,
    build_gene_id_array,
    ensure_phase5_dirs,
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
    parser = argparse.ArgumentParser(description="Evaluate cross-stage models on the Phase 4 tissue task.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode config.")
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


def predict_matrix(model: TransformerGenerator, values: np.ndarray, gene_ids: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    """Run model prediction on a dense matrix in serial batches.

    Inputs:
        model: Loaded scGPT model.
        values: Dense expression matrix.
        gene_ids: Vocabulary ID array.
        device: Torch device.
        batch_size: Inference batch size.

    Returns:
        np.ndarray: Predicted dense matrix.
    """
    predictions = []
    gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
    with torch.no_grad():
        for start in range(0, values.shape[0], batch_size):
            stop = min(start + batch_size, values.shape[0])
            batch_values = torch.from_numpy(values[start:stop]).to(device)
            batch_flags = torch.zeros_like(batch_values, dtype=torch.long, device=device)
            src = gene_id_tensor.unsqueeze(0).repeat(batch_values.size(0), 1)
            padding_mask = torch.zeros_like(batch_values, dtype=torch.bool, device=device)
            output = model(src, batch_values, batch_flags, padding_mask, CLS=False, CCE=False, MVC=False, ECS=False)["mlm_output"]
            predictions.append(output.cpu().numpy())
    return np.concatenate(predictions, axis=0)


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


def compute_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Compute model-level metrics.

    Inputs:
        pred: Predicted expression matrix.
        truth: True expression matrix.

    Returns:
        dict: Metric dictionary.
    """
    corr = pearsonr(pred.mean(axis=0), truth.mean(axis=0))[0] if np.std(pred.mean(axis=0)) > 0 and np.std(truth.mean(axis=0)) > 0 else 0.0
    mse = float(np.mean((pred - truth) ** 2))
    mae = float(np.mean(np.abs(pred - truth)))
    return {
        "mse": mse,
        "mae": mae,
        "pearson_mean_expression": float(corr),
        "log10_mse": float(np.log10(max(mse, 1e-12))),
        "log10_mae": float(np.log10(max(mae, 1e-12))),
    }


def compute_patient_metrics(pred: np.ndarray, truth: np.ndarray, patient_ids: list[str], model_name: str) -> list[dict]:
    """Compute patient-level metrics.

    Inputs:
        pred: Predicted expression matrix.
        truth: True expression matrix.
        patient_ids: Patient labels.
        model_name: Model label.

    Returns:
        list[dict]: Per-patient metric rows.
    """
    rows = []
    labels = np.asarray(patient_ids)
    for patient_id in sorted(set(patient_ids)):
        idx = np.where(labels == patient_id)[0]
        patient_pred = pred[idx]
        patient_truth = truth[idx]
        corr = pearsonr(patient_pred.mean(axis=0), patient_truth.mean(axis=0))[0] if np.std(patient_pred.mean(axis=0)) > 0 and np.std(patient_truth.mean(axis=0)) > 0 else 0.0
        mse = float(np.mean((patient_pred - patient_truth) ** 2))
        mae = float(np.mean(np.abs(patient_pred - patient_truth)))
        rows.append(
            {
                "model": model_name,
                "patient_id": patient_id,
                "cells": int(len(idx)),
                "mse": mse,
                "mae": mae,
                "pearson_mean_expression": float(corr),
                "log10_mse": float(np.log10(max(mse, 1e-12))),
                "log10_mae": float(np.log10(max(mae, 1e-12))),
            }
        )
    return rows


def evaluate_cross_stage(config_path: Path, test: bool) -> dict:
    """Evaluate Phase 1, Phase 3, and Phase 4 checkpoints on the tissue test split.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode overrides.

    Returns:
        dict: Evaluation summary.
    """
    ensure_phase5_dirs()
    resolved = resolve_mode_config(config_path, test=test)
    set_random_seed(int(resolved["seed"]))
    device = torch.device("cuda" if resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    batch_size = int(resolved["tissue_batch_size"])

    existing_tissue_metrics = Path(resolved["phase4_eval_dir"]) / "tissue_metrics.csv"
    existing_patient_metrics = Path(resolved["phase4_eval_dir"]) / "patient_metrics.csv"
    if existing_tissue_metrics.exists() and existing_patient_metrics.exists():
        metric_frame = pd.read_csv(existing_tissue_metrics).copy()
        patient_frame = pd.read_csv(existing_patient_metrics).copy()
        if "phase3_finetuned" in metric_frame["model"].tolist():
            metric_frame["model"] = metric_frame["model"].replace({"phase3_finetuned": "phase3_perturb_finetuned"})
        if "phase3_finetuned" in patient_frame["model"].tolist():
            patient_frame["model"] = patient_frame["model"].replace({"phase3_finetuned": "phase3_perturb_finetuned"})
        metric_frame["log10_mse"] = metric_frame["mse"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))
        metric_frame["log10_mae"] = metric_frame["mae"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))
        patient_frame["log10_mse"] = patient_frame["mse"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))
        patient_frame["log10_mae"] = patient_frame["mae"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))
        metric_frame.to_csv(METRIC_ROOT / "cross_stage_tissue_metrics.csv", index=False)
        patient_frame.to_csv(TABLE_ROOT / "cross_stage_patient_metrics.csv", index=False)
        summary = {
            "n_test_cells": int(patient_frame["cells"].sum() / max(patient_frame["model"].nunique(), 1)),
            "selected_genes": None,
            "models": metric_frame.to_dict(orient="records"),
            "source": "reused_phase4_eval",
        }
        write_json(REPORT_ROOT / "cross_stage_tissue_summary.json", summary)
        append_phase5_log("Reused existing Phase 4 tissue evaluation outputs for Phase 5 cross-stage metrics.")
        return summary

    vocab_map = load_checkpoint_vocab(Path(resolved["pretrained_checkpoint_dir"]) / "vocab.json")
    selected_gene_names = load_phase4_selected_gene_names(Path(resolved["phase4_selected_genes_json"]))
    gene_ids = build_gene_id_array(selected_gene_names, vocab_map)
    keep_gene_names = [gene for gene, gene_id in zip(selected_gene_names, gene_ids) if gene_id >= 0]
    gene_ids = build_gene_id_array(keep_gene_names, vocab_map)

    tissue_adata = ad.read_h5ad(resolved["phase4_tissue_h5ad"])
    test_adata = tissue_adata[tissue_adata.obs["split"].astype(str) == "test"].copy()
    truth = dense_matrix_by_gene_names(test_adata, keep_gene_names)
    patient_ids = test_adata.obs["patient_id"].astype(str).tolist()

    model_specs = [
        ("phase1_frozen", Path(resolved["pretrained_checkpoint_dir"]) / "best_model.pt"),
        ("phase3_perturb_finetuned", Path(resolved["phase3_checkpoint"])),
        ("phase4_tissue_adapted", Path(resolved["phase4_checkpoint"])),
    ]
    rows = []
    patient_rows = []
    for model_name, state_path in model_specs:
        print(f"[Phase 5] Evaluating tissue task for {model_name}.")
        model = build_model_from_state(Path(resolved["pretrained_checkpoint_dir"]), state_path, device)
        pred = predict_matrix(model, truth, gene_ids, device, batch_size=batch_size)
        rows.append({"model": model_name, **compute_metrics(pred, truth)})
        patient_rows.extend(compute_patient_metrics(pred, truth, patient_ids, model_name))
        release_memory(model, pred)

    metric_frame = pd.DataFrame(rows)
    patient_frame = pd.DataFrame(patient_rows)
    metric_frame.to_csv(METRIC_ROOT / "cross_stage_tissue_metrics.csv", index=False)
    patient_frame.to_csv(TABLE_ROOT / "cross_stage_patient_metrics.csv", index=False)
    summary = {
        "n_test_cells": int(test_adata.n_obs),
        "selected_genes": int(len(keep_gene_names)),
        "models": rows,
    }
    write_json(REPORT_ROOT / "cross_stage_tissue_summary.json", summary)
    append_phase5_log("Completed Phase 5 cross-stage tissue evaluation.")
    return summary


def main() -> int:
    """Entry point for Phase 5 tissue evaluation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = evaluate_cross_stage(Path(args.config), test=args.test == "true")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Re-evaluates Phase 1, Phase 3, and Phase 4 checkpoints on the Phase 4 tissue task.
# - Runs serial low-memory inference and writes model-level and patient-level results.
