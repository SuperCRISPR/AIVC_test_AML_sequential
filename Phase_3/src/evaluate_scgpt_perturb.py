"""Evaluate frozen and fine-tuned perturbation models for Phase 3.

Inputs:
    - Compact Phase 3 perturbation dataset.
    - Frozen pretrained checkpoint.
    - Fine-tuned checkpoint output directory.

Outputs:
    - `metrics.json`
    - `metrics.csv`
    - `perturbation_metrics.csv`
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import anndata as ad
import numpy as np
import torch
import torch.nn.functional as F
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained
from scipy.stats import pearsonr
from torch.utils.data import DataLoader

from phase3_common import DEFAULT_CONFIG_PATH, ensure_phase3_dirs, load_json, load_checkpoint_vocab, resolve_mode_config, write_json
from train_scgpt_perturb import PerturbationDataset, build_perturbation_flags, choose_selected_genes, dense_matrix, load_training_inputs


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 perturbation checkpoints.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 3 config JSON path.")
    parser.add_argument("--checkpoint-dir", default=None, help="Optional override for the frozen pretrained checkpoint directory.")
    parser.add_argument("--finetuned-dir", required=True, help="Directory containing the fine-tuned checkpoints and metadata.")
    parser.add_argument("--input-h5ad", default=None, help="Optional override for the compact perturbation h5ad input.")
    parser.add_argument("--output-dir", default=None, help="Optional override for the evaluation output directory.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode config.")
    return parser.parse_args()


def build_model_from_state(checkpoint_dir: Path, state_path: Path, device: torch.device) -> TransformerGenerator:
    """Build and load a `TransformerGenerator` state dict.

    Inputs:
        checkpoint_dir: Frozen checkpoint directory.
        state_path: State-dict path to load.
        device: Torch device.

    Returns:
        TransformerGenerator: Loaded model.
    """
    config = json.loads((checkpoint_dir / "args.json").read_text(encoding="utf-8"))
    vocab = GeneVocab.from_file(checkpoint_dir / "vocab.json")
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


def predict_dataset(model: TransformerGenerator, loader: DataLoader, gene_ids: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run predictions for one split.

    Inputs:
        model: Loaded perturbation model.
        loader: Test DataLoader.
        gene_ids: Selected gene vocabulary IDs.
        device: Torch device.

    Returns:
        tuple[np.ndarray, np.ndarray, list[str]]: `(predictions, truth, perturbation_labels)`.
    """
    preds = []
    truths = []
    labels = []
    gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
    with torch.no_grad():
        for batch in loader:
            values = batch["values"].to(device)
            pert_flags = batch["pert_flags"].to(device)
            src = gene_id_tensor.unsqueeze(0).repeat(values.size(0), 1)
            padding_mask = torch.zeros_like(values, dtype=torch.bool, device=device)
            output = model(src, values, pert_flags, padding_mask, CLS=False, CCE=False, MVC=False, ECS=False)["mlm_output"]
            preds.append(output.cpu().numpy())
            truths.append(values.cpu().numpy())
            labels.extend(batch["label"])
    return np.concatenate(preds, axis=0), np.concatenate(truths, axis=0), labels


def per_perturbation_metrics(pred: np.ndarray, truth: np.ndarray, labels: list[str], control_mean: np.ndarray) -> list[dict]:
    """Compute perturbation-level evaluation metrics.

    Inputs:
        pred: Predicted expression matrix.
        truth: True expression matrix.
        labels: Perturbation labels.
        control_mean: Mean control expression vector.

    Returns:
        list[dict]: Per-perturbation metric rows.
    """
    rows = []
    label_series = np.asarray(labels)
    for perturbation in sorted(set(labels)):
        idx = np.where(label_series == perturbation)[0]
        truth_mean = truth[idx].mean(axis=0)
        pred_mean = pred[idx].mean(axis=0)
        delta_truth = truth_mean - control_mean
        delta_pred = pred_mean - control_mean
        pearson_mean = pearsonr(truth_mean, pred_mean)[0] if np.std(truth_mean) > 0 and np.std(pred_mean) > 0 else 0.0
        pearson_delta = pearsonr(delta_truth, delta_pred)[0] if np.std(delta_truth) > 0 and np.std(delta_pred) > 0 else 0.0
        top_k = 20
        top_truth = set(np.argsort(-np.abs(delta_truth))[:top_k])
        top_pred = set(np.argsort(-np.abs(delta_pred))[:top_k])
        overlap = len(top_truth & top_pred) / top_k
        rows.append(
            {
                "perturbation_gene": perturbation,
                "cells": int(len(idx)),
                "mse": float(np.mean((pred[idx] - truth[idx]) ** 2)),
                "mae": float(np.mean(np.abs(pred[idx] - truth[idx]))),
                "pearson_mean_expression": float(pearson_mean),
                "pearson_delta_vs_ctrl": float(pearson_delta),
                "topk_delta_overlap": float(overlap),
            }
        )
    return rows


def evaluate(args: argparse.Namespace) -> dict:
    """Evaluate frozen and fine-tuned checkpoints.

    Inputs:
        args: Parsed CLI arguments.

    Returns:
        dict: Evaluation summary.
    """
    ensure_phase3_dirs()
    resolved = resolve_mode_config(Path(args.config), test=args.test == "true")
    checkpoint_dir = Path(args.checkpoint_dir or resolved["checkpoint_dir"])
    input_h5ad = Path(args.input_h5ad or resolved["input_h5ad"])
    output_dir = Path(args.output_dir or "Phase_3/artifacts/eval")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")

    vocab_map = load_checkpoint_vocab(Path(resolved["vocab_path"]))
    datasets, gene_ids, selected_gene_names = load_training_inputs(input_h5ad, resolved, vocab_map)
    test_loader = DataLoader(datasets["test"], batch_size=resolved["batch_size"], shuffle=False, num_workers=resolved["num_workers"])
    input_adata = ad.read_h5ad(input_h5ad)
    control_subset = input_adata[input_adata.obs["condition"].astype(str) == "ctrl"].copy()
    if control_subset.n_obs == 0:
        control_subset = input_adata[input_adata.obs["split"].astype(str) == "train"].copy()
    control_values = dense_matrix(control_subset, selected_gene_names)
    control_mean = control_values.mean(axis=0)

    frozen_model = build_model_from_state(checkpoint_dir, checkpoint_dir / "best_model.pt", device)
    finetuned_model = build_model_from_state(checkpoint_dir, Path(args.finetuned_dir) / "best_model.pt", device)

    frozen_pred, truth, labels = predict_dataset(frozen_model, test_loader, gene_ids, device)
    finetuned_pred, _, _ = predict_dataset(finetuned_model, test_loader, gene_ids, device)

    model_rows = []
    perturb_rows = []
    for model_name, pred in [("frozen_pretrained", frozen_pred), ("finetuned", finetuned_pred)]:
        mse = float(np.mean((pred - truth) ** 2))
        mae = float(np.mean(np.abs(pred - truth)))
        mean_corr = pearsonr(pred.mean(axis=0), truth.mean(axis=0))[0] if np.std(pred.mean(axis=0)) > 0 and np.std(truth.mean(axis=0)) > 0 else 0.0
        model_rows.append(
            {
                "model": model_name,
                "mse": mse,
                "mae": mae,
                "pearson_mean_expression": float(mean_corr),
            }
        )
        per_pert_rows = per_perturbation_metrics(pred, truth, labels, control_mean)
        for row in per_pert_rows:
            row["model"] = model_name
        perturb_rows.extend(per_pert_rows)

    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(model_rows[0].keys()))
        writer.writeheader()
        writer.writerows(model_rows)
    with (output_dir / "perturbation_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(perturb_rows[0].keys()))
        writer.writeheader()
        writer.writerows(perturb_rows)
    summary = {"models": model_rows, "n_test_cells": int(len(labels))}
    write_json(output_dir / "metrics.json", summary)
    return summary


def main() -> int:
    """Entry point for evaluation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = evaluate(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
