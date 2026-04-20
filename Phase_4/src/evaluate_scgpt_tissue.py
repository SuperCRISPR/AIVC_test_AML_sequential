"""Evaluate Phase 4 tissue adaptation and perturbation retention.

Inputs:
    - Annotated Phase 4 tissue `.h5ad`.
    - Optional external-validation `.h5ad`.
    - Phase 1 pretrained checkpoint.
    - Phase 3 checkpoint.
    - Phase 4 fine-tuned checkpoint directory.

Outputs:
    - Tissue metrics tables and JSON summaries.
    - Patient-level metrics tables.
    - Retention summary tables derived from Phase 3 evaluation logic.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

from phase4_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained
from torch.utils.data import DataLoader

from phase4_common import (
    DEFAULT_CONFIG_PATH,
    PHASE3_CONFIG,
    append_phase4_log,
    build_gene_id_array,
    choose_selected_gene_names,
    ensure_phase4_dirs,
    load_checkpoint_vocab,
    load_json,
    resolve_mode_config,
    resolve_phase3_checkpoint,
    write_json,
)
from train_scgpt_tissue import ExpressionDataset, build_zero_perturbation_flags, dense_matrix_by_gene_names, subset_adata_for_mode


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Evaluate Phase 4 tissue checkpoints.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 4 config JSON path.")
    parser.add_argument("--pretrained-checkpoint-dir", default=None, help="Optional override for the Phase 1 checkpoint directory.")
    parser.add_argument("--phase3-checkpoint", default=None, help="Optional override for the Phase 3 checkpoint.")
    parser.add_argument("--input-h5ad", default=None, help="Optional override for the annotated tissue h5ad.")
    parser.add_argument("--external-h5ad", default=None, help="Optional override for the annotated external h5ad.")
    parser.add_argument("--finetuned-dir", required=True, help="Directory containing the Phase 4 fine-tuned model.")
    parser.add_argument("--output-dir", default=None, help="Optional override for the Phase 4 evaluation output directory.")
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


def load_selected_gene_names(finetuned_dir: Path, tissue_adata: ad.AnnData, vocab_map: dict[str, int], max_seq_len: int) -> tuple[list[str], np.ndarray]:
    """Resolve the selected gene-name list used for evaluation.

    Inputs:
        finetuned_dir: Fine-tuned model directory.
        tissue_adata: Tissue AnnData.
        vocab_map: scGPT vocabulary mapping.
        max_seq_len: Maximum number of selected genes.

    Returns:
        tuple[list[str], np.ndarray]: Selected gene-name list and gene IDs.
    """
    selected_path = finetuned_dir.parent / "result" / "selected_genes.json"
    if selected_path.exists():
        payload = load_json(selected_path)
        selected_gene_names = payload.get("selected_gene_names", [])
    else:
        train_adata = tissue_adata[tissue_adata.obs["split"].astype(str) == "train"].copy()
        selected_gene_names = choose_selected_gene_names(train_adata, max_seq_len)
    gene_ids = build_gene_id_array(selected_gene_names, vocab_map)
    keep_gene_names = [gene_name for gene_name, gene_id in zip(selected_gene_names, gene_ids) if gene_id >= 0]
    return keep_gene_names, build_gene_id_array(keep_gene_names, vocab_map)


def build_tissue_dataset(adata: ad.AnnData, selected_gene_names: list[str]) -> ExpressionDataset:
    """Build a Phase 4 evaluation dataset from tissue cells.

    Inputs:
        adata: Tissue AnnData.
        selected_gene_names: Ordered selected gene-name list.

    Returns:
        ExpressionDataset: Evaluation dataset.
    """
    values = dense_matrix_by_gene_names(adata, selected_gene_names)
    pert_flags = build_zero_perturbation_flags(adata.n_obs, len(selected_gene_names))
    labels = adata.obs["patient_id"].astype(str).tolist()
    return ExpressionDataset(values, pert_flags, labels)


def predict_dataset(model: TransformerGenerator, loader: DataLoader, gene_ids: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run predictions for one evaluation split.

    Inputs:
        model: Loaded scGPT model.
        loader: Evaluation dataloader.
        gene_ids: Selected gene vocabulary IDs.
        device: Torch device.

    Returns:
        tuple[np.ndarray, np.ndarray, list[str]]: Predictions, truths, and labels.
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


def release_memory(*objects) -> None:
    """Release Python and CUDA memory after one evaluation stage.

    Inputs:
        *objects: Objects that should be deleted.

    Outputs:
        None. Attempts to free CPU and GPU memory.
    """
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def compute_model_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Compute model-level evaluation metrics.

    Inputs:
        pred: Predicted expression matrix.
        truth: True expression matrix.

    Returns:
        dict: Model-level metric dictionary.
    """
    mean_corr = pearsonr(pred.mean(axis=0), truth.mean(axis=0))[0] if np.std(pred.mean(axis=0)) > 0 and np.std(truth.mean(axis=0)) > 0 else 0.0
    return {
        "mse": float(np.mean((pred - truth) ** 2)),
        "mae": float(np.mean(np.abs(pred - truth))),
        "pearson_mean_expression": float(mean_corr),
    }


def compute_patient_metrics(pred: np.ndarray, truth: np.ndarray, patient_ids: list[str], model_name: str) -> list[dict]:
    """Compute patient-level evaluation metrics.

    Inputs:
        pred: Predicted expression matrix.
        truth: True expression matrix.
        patient_ids: Patient IDs for each row.
        model_name: Model label.

    Returns:
        list[dict]: Per-patient metric rows.
    """
    rows = []
    label_array = np.asarray(patient_ids)
    for patient_id in sorted(set(patient_ids)):
        idx = np.where(label_array == patient_id)[0]
        patient_pred = pred[idx]
        patient_truth = truth[idx]
        corr = pearsonr(patient_pred.mean(axis=0), patient_truth.mean(axis=0))[0] if np.std(patient_pred.mean(axis=0)) > 0 and np.std(patient_truth.mean(axis=0)) > 0 else 0.0
        rows.append(
            {
                "model": model_name,
                "patient_id": patient_id,
                "cells": int(len(idx)),
                "mse": float(np.mean((patient_pred - patient_truth) ** 2)),
                "mae": float(np.mean(np.abs(patient_pred - patient_truth))),
                "pearson_mean_expression": float(corr),
            }
        )
    return rows


def run_phase3_retention_eval(
    pretrained_checkpoint_dir: Path,
    phase3_checkpoint_dir: Path,
    phase4_finetuned_dir: Path,
    resolved: dict,
    output_dir: Path,
    test: bool,
) -> pd.DataFrame:
    """Reuse the Phase 3 evaluation pipeline for perturbation-retention checks.

    Inputs:
        pretrained_checkpoint_dir: Phase 1 checkpoint directory.
        phase3_checkpoint_dir: Directory containing the Phase 3 best model.
        phase4_finetuned_dir: Directory containing the Phase 4 best model.
        resolved: Resolved Phase 4 config.
        output_dir: Phase 4 evaluation output directory.

    Returns:
        pd.DataFrame: Combined retention summary table.
    """
    project_root = Path(__file__).resolve().parents[2]
    phase3_eval_dir = output_dir / "retention_phase3"
    phase4_eval_dir = output_dir / "retention_phase4"
    phase3_eval_dir.mkdir(parents=True, exist_ok=True)
    phase4_eval_dir.mkdir(parents=True, exist_ok=True)
    phase3_src = (project_root / "Phase_3" / "src").resolve()
    if str(phase3_src) not in sys.path:
        sys.path.insert(0, str(phase3_src))
    import evaluate_scgpt_perturb as phase3_eval_module
    from train_scgpt_perturb import load_training_inputs as phase3_load_training_inputs

    phase3_resolved = phase3_eval_module.resolve_mode_config(
        Path(resolved.get("phase3_config_path", PHASE3_CONFIG)),
        test=test,
    )
    phase3_input_h5ad = Path(resolved["phase3_data_h5ad"])
    phase3_device = torch.device("cuda" if phase3_resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    vocab_map = load_checkpoint_vocab(Path(phase3_resolved["vocab_path"]))
    phase3_datasets, phase3_gene_ids, selected_gene_names = phase3_load_training_inputs(
        phase3_input_h5ad,
        phase3_resolved,
        vocab_map,
    )
    retention_batch_size = min(int(phase3_resolved["batch_size"]), 8)
    phase3_test_loader = DataLoader(
        phase3_datasets["test"],
        batch_size=retention_batch_size,
        shuffle=False,
        num_workers=phase3_resolved["num_workers"],
    )
    input_adata = ad.read_h5ad(phase3_input_h5ad)
    control_subset = input_adata[input_adata.obs["condition"].astype(str) == "ctrl"].copy()
    if control_subset.n_obs == 0:
        control_subset = input_adata[input_adata.obs["split"].astype(str) == "train"].copy()
    control_values = phase3_eval_module.dense_matrix(control_subset, selected_gene_names)
    control_mean = control_values.mean(axis=0)

    def run_one_retention_eval(finetuned_dir: Path, eval_dir: Path) -> pd.DataFrame:
        """Run one low-memory Phase 3-style retention evaluation.

        Inputs:
            finetuned_dir: Directory containing `best_model.pt`.
            eval_dir: Output directory for metrics.

        Returns:
            pd.DataFrame: Model-level metrics table.
        """
        eval_dir.mkdir(parents=True, exist_ok=True)
        model_specs = [
            ("frozen_pretrained", pretrained_checkpoint_dir / "best_model.pt"),
            ("finetuned", finetuned_dir / "best_model.pt"),
        ]
        model_rows = []
        perturb_rows = []
        for model_name, state_path in model_specs:
            print(f"[Phase 4] Running perturbation-retention evaluation for {model_name} from {state_path}.")
            model = phase3_eval_module.build_model_from_state(pretrained_checkpoint_dir, state_path, phase3_device)
            pred, truth, labels = phase3_eval_module.predict_dataset(model, phase3_test_loader, phase3_gene_ids, phase3_device)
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
            per_pert_rows = phase3_eval_module.per_perturbation_metrics(pred, truth, labels, control_mean)
            for row in per_pert_rows:
                row["model"] = model_name
            perturb_rows.extend(per_pert_rows)
            release_memory(model, pred, truth, labels)

        with (eval_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(model_rows[0].keys()))
            writer.writeheader()
            writer.writerows(model_rows)
        with (eval_dir / "perturbation_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(perturb_rows[0].keys()))
            writer.writeheader()
            writer.writerows(perturb_rows)
        write_json(eval_dir / "metrics.json", {"models": model_rows, "n_test_cells": int(len(phase3_datasets["test"]))})
        return pd.DataFrame(model_rows)

    retention_phase3 = run_one_retention_eval(phase3_checkpoint_dir, phase3_eval_dir)
    retention_phase4 = run_one_retention_eval(phase4_finetuned_dir, phase4_eval_dir)

    phase1_row = retention_phase4[retention_phase4["model"] == "frozen_pretrained"].copy().iloc[[0]]
    phase1_row.loc[:, "model"] = "phase1_frozen"
    phase3_row = retention_phase3[retention_phase3["model"] == "finetuned"].copy().iloc[[0]]
    phase3_row.loc[:, "model"] = "phase3_finetuned"
    phase4_row = retention_phase4[retention_phase4["model"] == "finetuned"].copy().iloc[[0]]
    phase4_row.loc[:, "model"] = "phase4_tissue_adapted"
    summary = pd.concat([phase1_row, phase3_row, phase4_row], axis=0, ignore_index=True)
    summary.to_csv(output_dir / "retention_summary.csv", index=False)
    release_memory(input_adata, control_subset, control_values, phase3_test_loader)
    return summary


def evaluate_one_model(
    model_name: str,
    state_path: Path,
    pretrained_checkpoint_dir: Path,
    loader: DataLoader,
    gene_ids: np.ndarray,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    """Evaluate one model and release memory before the next one.

    Inputs:
        model_name: Model label.
        state_path: Checkpoint state-dict path.
        pretrained_checkpoint_dir: Phase 1 checkpoint directory.
        loader: Evaluation dataloader.
        gene_ids: Selected gene vocabulary IDs.
        device: Torch device.

    Returns:
        tuple[dict, list[dict]]: Model-level row and patient-level rows.
    """
    print(f"[Phase 4] Evaluating model {model_name} from {state_path}.")
    model = build_model_from_state(pretrained_checkpoint_dir, state_path, device)
    pred, truth, labels = predict_dataset(model, loader, gene_ids, device)
    metric_row = {"model": model_name, **compute_model_metrics(pred, truth)}
    patient_rows = compute_patient_metrics(pred, truth, labels, model_name)
    release_memory(model, pred, truth, labels)
    return metric_row, patient_rows


def evaluate(args: argparse.Namespace) -> dict:
    """Evaluate Phase 4 tissue adaptation and retention.

    Inputs:
        args: Parsed CLI arguments.

    Returns:
        dict: Evaluation summary.
    """
    ensure_phase4_dirs()
    resolved = resolve_mode_config(Path(args.config), test=args.test == "true")
    pretrained_checkpoint_dir = Path(args.pretrained_checkpoint_dir or resolved["pretrained_checkpoint_dir"])
    phase3_checkpoint = resolve_phase3_checkpoint(args.phase3_checkpoint, resolved)
    input_h5ad = Path(args.input_h5ad or resolved["tissue_h5ad"])
    external_h5ad = Path(args.external_h5ad or resolved["external_h5ad"])
    finetuned_dir = Path(args.finetuned_dir)
    output_dir = Path(args.output_dir or resolved["eval_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")

    vocab_map = load_checkpoint_vocab(Path(resolved["vocab_path"]))
    tissue_adata = ad.read_h5ad(input_h5ad)
    tissue_adata = subset_adata_for_mode(tissue_adata, resolved)
    test_adata = tissue_adata[tissue_adata.obs["split"].astype(str) == "test"].copy()
    if test_adata.n_obs == 0:
        raise ValueError("No test cells are available in the Phase 4 tissue dataset.")
    selected_gene_names, gene_ids = load_selected_gene_names(finetuned_dir, tissue_adata, vocab_map, int(resolved["max_seq_len"]))
    test_dataset = build_tissue_dataset(test_adata, selected_gene_names)
    test_loader = DataLoader(test_dataset, batch_size=resolved["batch_size"], shuffle=False, num_workers=resolved["num_workers"])

    tissue_rows = []
    patient_rows = []
    model_specs = [("phase1_frozen", pretrained_checkpoint_dir / "best_model.pt")]
    if phase3_checkpoint is not None and phase3_checkpoint.exists():
        model_specs.append(("phase3_finetuned", phase3_checkpoint))
    model_specs.append(("phase4_tissue_adapted", finetuned_dir / "best_model.pt"))
    for model_name, state_path in model_specs:
        metric_row, model_patient_rows = evaluate_one_model(
            model_name=model_name,
            state_path=state_path,
            pretrained_checkpoint_dir=pretrained_checkpoint_dir,
            loader=test_loader,
            gene_ids=gene_ids,
            device=device,
        )
        tissue_rows.append(metric_row)
        patient_rows.extend(model_patient_rows)

    with (output_dir / "tissue_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tissue_rows[0].keys()))
        writer.writeheader()
        writer.writerows(tissue_rows)
    with (output_dir / "patient_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(patient_rows[0].keys()))
        writer.writeheader()
        writer.writerows(patient_rows)

    external_summary = None
    if bool(resolved.get("run_external_eval", False)) and external_h5ad.exists():
        external_adata = ad.read_h5ad(external_h5ad)
        if external_adata.n_obs > 0:
            external_dataset = build_tissue_dataset(external_adata, selected_gene_names)
            external_loader = DataLoader(external_dataset, batch_size=resolved["batch_size"], shuffle=False, num_workers=resolved["num_workers"])
            external_rows = []
            for model_name, state_path in model_specs:
                metric_row, _ = evaluate_one_model(
                    model_name=model_name,
                    state_path=state_path,
                    pretrained_checkpoint_dir=pretrained_checkpoint_dir,
                    loader=external_loader,
                    gene_ids=gene_ids,
                    device=device,
                )
                external_rows.append(metric_row)
            with (output_dir / "external_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(external_rows[0].keys()))
                writer.writeheader()
                writer.writerows(external_rows)
            external_summary = external_rows
            release_memory(external_adata, external_dataset, external_loader)

    if phase3_checkpoint is None:
        raise ValueError("Phase 3 checkpoint is required for Phase 4 retention evaluation.")
    release_memory(tissue_adata, test_adata, test_dataset, test_loader)
    retention_summary = run_phase3_retention_eval(
        pretrained_checkpoint_dir=pretrained_checkpoint_dir,
        phase3_checkpoint_dir=phase3_checkpoint.parent,
        phase4_finetuned_dir=finetuned_dir,
        resolved=resolved,
        output_dir=output_dir,
        test=args.test == "true",
    )

    summary = {
        "n_test_cells": int(test_adata.n_obs),
        "tissue_models": tissue_rows,
        "external_models": external_summary,
        "retention_models": retention_summary.to_dict(orient="records"),
        "selected_genes": int(len(selected_gene_names)),
    }
    write_json(output_dir / "summary.json", summary)
    append_phase4_log(f"Completed Phase 4 evaluation under {output_dir}.")
    return summary


def main() -> int:
    """Entry point for Phase 4 evaluation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = evaluate(args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Evaluates held-out patient tissue performance and perturbation retention for Phase 4.
# - Reuses the Phase 3 perturbation-evaluation pipeline to quantify forgetting after tissue adaptation.
