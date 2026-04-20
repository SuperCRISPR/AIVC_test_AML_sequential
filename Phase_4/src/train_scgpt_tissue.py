"""Train a Phase 4 patient-tissue scGPT model.

Inputs:
    - External JSON config with `common`, `test_mode`, and `real_mode`.
    - Annotated Phase 4 tissue `.h5ad`.
    - Phase 1 pretrained checkpoint directory.
    - Optional Phase 3 checkpoint and replay dataset.

Outputs:
    - Training metadata JSON.
    - Best and last checkpoint files.
    - Per-epoch metrics CSV/JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterator

from phase4_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import numpy as np
import torch
import torch.nn.functional as F
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained
from torch import nn
from torch.utils.data import DataLoader, Dataset

from phase4_common import (
    DEFAULT_CONFIG_PATH,
    append_phase4_log,
    build_gene_id_array,
    choose_selected_gene_names,
    ensure_phase4_dirs,
    load_checkpoint_vocab,
    prepare_output_run_dir,
    resolve_mode_config,
    resolve_phase3_checkpoint,
    write_json,
)
from plot_phase4_results import plot_epoch_metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Train the Phase 4 scGPT tissue model.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 4 JSON config path.")
    parser.add_argument("--pretrained-checkpoint-dir", default=None, help="Optional override for the Phase 1 pretrained checkpoint directory.")
    parser.add_argument("--phase3-checkpoint", default=None, help="Optional override for the Phase 3 initialization checkpoint.")
    parser.add_argument("--input-h5ad", default=None, help="Optional override for the Phase 4 tissue h5ad input.")
    parser.add_argument("--replay-input-h5ad", default=None, help="Optional override for the Phase 3 replay h5ad input.")
    parser.add_argument("--output-dir", default=None, help="Optional override for the Phase 4 output root.")
    parser.add_argument("--resume-checkpoint", default=None, help="Optional Phase 4 checkpoint path for resumed training.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode hyperparameters.")
    return parser.parse_args()


class ExpressionDataset(Dataset):
    """Simple expression dataset used by Phase 4 training.

    Inputs:
        values: Expression matrix of shape `(cells, genes)`.
        pert_flags: Binary perturbation-flag matrix.
        labels: Free-text labels for debugging and bookkeeping.

    Outputs:
        PyTorch-ready samples.
    """

    def __init__(self, values: np.ndarray, pert_flags: np.ndarray, labels: list[str]) -> None:
        self.values = values.astype(np.float32)
        self.pert_flags = pert_flags.astype(np.int64)
        self.labels = labels

    def __len__(self) -> int:
        """Return dataset length.

        Returns:
            int: Number of cells.
        """
        return len(self.values)

    def __getitem__(self, index: int) -> dict:
        """Return one training sample.

        Inputs:
            index: Sample index.

        Returns:
            dict: Sample dictionary.
        """
        return {
            "values": torch.from_numpy(self.values[index]),
            "pert_flags": torch.from_numpy(self.pert_flags[index]),
            "label": self.labels[index],
        }


def subset_adata_for_mode(adata: ad.AnnData, resolved: dict) -> ad.AnnData:
    """Apply mode-specific split caps.

    Inputs:
        adata: Input AnnData.
        resolved: Resolved Phase 4 config.

    Returns:
        ad.AnnData: Possibly subset AnnData.
    """
    per_split_limits = {
        "train": resolved.get("max_train_cells"),
        "validation": resolved.get("max_val_cells"),
        "test": resolved.get("max_test_cells"),
    }
    slices = []
    for split_name, limit in per_split_limits.items():
        split_view = adata[adata.obs["split"].astype(str) == split_name].copy()
        if limit is not None:
            split_view = split_view[: int(limit)].copy()
        if split_view.n_obs > 0:
            slices.append(split_view)
    if not slices:
        return adata
    return ad.concat(slices, axis=0, join="outer", merge="same", fill_value=0)


def dense_matrix_by_gene_names(adata: ad.AnnData, selected_gene_names: list[str]) -> np.ndarray:
    """Extract a dense matrix aligned to a selected gene-name list.

    Inputs:
        adata: Input AnnData.
        selected_gene_names: Ordered unique gene-name list.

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


def build_zero_perturbation_flags(n_cells: int, n_genes: int) -> np.ndarray:
    """Build a zero perturbation-flag matrix for tissue data.

    Inputs:
        n_cells: Number of cells.
        n_genes: Number of selected genes.

    Returns:
        np.ndarray: Zero-valued flag matrix.
    """
    return np.zeros((n_cells, n_genes), dtype=np.int64)


def build_replay_perturbation_flags(adata: ad.AnnData, selected_gene_names: list[str]) -> np.ndarray:
    """Build perturbation flags for replay cells aligned to selected genes.

    Inputs:
        adata: Phase 3 replay AnnData.
        selected_gene_names: Ordered selected gene-name list.

    Returns:
        np.ndarray: Binary perturbation-flag matrix.
    """
    gene_to_idx = {gene_name: index for index, gene_name in enumerate(selected_gene_names)}
    flags = np.zeros((adata.n_obs, len(selected_gene_names)), dtype=np.int64)
    perturbations = adata.obs["perturbation_gene"].astype(str).tolist()
    for row_index, perturbation in enumerate(perturbations):
        for token in perturbation.split("|"):
            token = token.strip()
            if token in gene_to_idx:
                flags[row_index, gene_to_idx[token]] = 1
    return flags


def load_tissue_inputs(input_h5ad: Path, resolved: dict, vocab_map: dict[str, int]) -> tuple[dict[str, ExpressionDataset], np.ndarray, list[str]]:
    """Load Phase 4 tissue train/validation/test datasets.

    Inputs:
        input_h5ad: Annotated tissue h5ad path.
        resolved: Resolved Phase 4 config.
        vocab_map: scGPT vocabulary mapping.

    Returns:
        tuple[dict[str, ExpressionDataset], np.ndarray, list[str]]: Tissue datasets,
        selected gene IDs, and selected gene names.
    """
    adata = ad.read_h5ad(input_h5ad)
    adata = subset_adata_for_mode(adata, resolved)
    train_adata = adata[adata.obs["split"].astype(str) == "train"].copy()
    selected_gene_names = choose_selected_gene_names(train_adata, int(resolved["max_seq_len"]))
    gene_ids = build_gene_id_array(selected_gene_names, vocab_map)
    keep_gene_names = [gene_name for gene_name, gene_id in zip(selected_gene_names, gene_ids) if gene_id >= 0]
    gene_ids = build_gene_id_array(keep_gene_names, vocab_map)
    if len(keep_gene_names) == 0:
        raise ValueError("No tissue genes matched the checkpoint vocabulary.")

    datasets = {}
    for split_name in ("train", "validation", "test"):
        split_adata = adata[adata.obs["split"].astype(str) == split_name].copy()
        if split_adata.n_obs == 0:
            continue
        values = dense_matrix_by_gene_names(split_adata, keep_gene_names)
        pert_flags = build_zero_perturbation_flags(split_adata.n_obs, len(keep_gene_names))
        labels = split_adata.obs["patient_id"].astype(str).tolist()
        datasets[split_name] = ExpressionDataset(values, pert_flags, labels)
    return datasets, gene_ids, keep_gene_names


def add_replay_to_train_dataset(
    train_dataset: ExpressionDataset,
    replay_h5ad: Path,
    selected_gene_names: list[str],
    resolved: dict,
) -> tuple[ExpressionDataset, dict]:
    """Optionally augment the training set with Phase 3 replay cells.

    Inputs:
        train_dataset: Tissue training dataset.
        replay_h5ad: Phase 3 compact perturbation h5ad.
        selected_gene_names: Ordered selected tissue gene names.
        resolved: Resolved Phase 4 config.

    Returns:
        tuple[ExpressionDataset, dict]: Possibly augmented dataset and replay summary.
    """
    if not bool(resolved.get("use_replay", False)):
        return train_dataset, {"use_replay": False, "replay_cells": 0}

    replay_adata = ad.read_h5ad(replay_h5ad)
    replay_train = replay_adata[replay_adata.obs["split"].astype(str) == "train"].copy()
    if replay_train.n_obs == 0:
        return train_dataset, {"use_replay": True, "replay_cells": 0}

    max_replay_cells = resolved.get("max_replay_cells")
    requested_cells = int(len(train_dataset) * float(resolved.get("replay_fraction", 0.1)))
    replay_cells = min(replay_train.n_obs, requested_cells if requested_cells > 0 else replay_train.n_obs)
    if max_replay_cells is not None:
        replay_cells = min(replay_cells, int(max_replay_cells))
    replay_train = replay_train[: replay_cells].copy()

    replay_values = dense_matrix_by_gene_names(replay_train, selected_gene_names)
    replay_flags = build_replay_perturbation_flags(replay_train, selected_gene_names)
    replay_labels = replay_train.obs["perturbation_gene"].astype(str).tolist()

    merged_values = np.concatenate([train_dataset.values, replay_values], axis=0)
    merged_flags = np.concatenate([train_dataset.pert_flags, replay_flags], axis=0)
    merged_labels = list(train_dataset.labels) + replay_labels
    replay_summary = {
        "use_replay": True,
        "replay_cells": int(replay_cells),
        "replay_source_h5ad": str(replay_h5ad),
    }
    return ExpressionDataset(merged_values, merged_flags, merged_labels), replay_summary


def build_model(pretrained_checkpoint_dir: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Build a `TransformerGenerator` from the Phase 1 pretrained checkpoint.

    Inputs:
        pretrained_checkpoint_dir: Phase 1 checkpoint directory.
        device: Torch device.

    Returns:
        tuple[nn.Module, dict]: Model and checkpoint config.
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
    state_dict = torch.load(pretrained_checkpoint_dir / "best_model.pt", map_location=device)
    load_pretrained(model, state_dict, verbose=False)
    model.to(device)
    return model, config


def iterate_batches(loader: DataLoader, model: nn.Module, gene_ids: np.ndarray, device: torch.device) -> Iterator[tuple[torch.Tensor, torch.Tensor, list[str]]]:
    """Yield predictions and targets for each batch.

    Inputs:
        loader: DataLoader.
        model: Tissue model.
        gene_ids: Vocabulary ID array.
        device: Torch device.

    Yields:
        tuple[torch.Tensor, torch.Tensor, list[str]]: Predictions, targets, labels.
    """
    gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
    for batch in loader:
        values = batch["values"].to(device)
        pert_flags = batch["pert_flags"].to(device)
        src = gene_id_tensor.unsqueeze(0).repeat(values.size(0), 1)
        padding_mask = torch.zeros_like(values, dtype=torch.bool, device=device)
        outputs = model(src, values, pert_flags, padding_mask, CLS=False, CCE=False, MVC=False, ECS=False)
        yield outputs["mlm_output"], values, batch["label"]


def evaluate_loader(loader: DataLoader, model: nn.Module, gene_ids: np.ndarray, device: torch.device) -> tuple[float, float]:
    """Evaluate mean MSE and MAE for one dataloader.

    Inputs:
        loader: DataLoader.
        model: Tissue model.
        gene_ids: Vocabulary ID array.
        device: Torch device.

    Returns:
        tuple[float, float]: Mean `(mse, mae)`.
    """
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_batches = 0
    with torch.no_grad():
        for pred, target, _ in iterate_batches(loader, model, gene_ids, device):
            total_mse += F.mse_loss(pred, target).item()
            total_mae += F.l1_loss(pred, target).item()
            total_batches += 1
    if total_batches == 0:
        return 0.0, 0.0
    return total_mse / total_batches, total_mae / total_batches


def save_epoch_metrics(path: Path, rows: list[dict]) -> None:
    """Write per-epoch metrics to CSV.

    Inputs:
        path: Output CSV path.
        rows: Metric rows.

    Outputs:
        None. Writes the CSV file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_model(args: argparse.Namespace) -> dict:
    """Train the Phase 4 tissue model.

    Inputs:
        args: Parsed CLI arguments.

    Returns:
        dict: Training summary.
    """
    ensure_phase4_dirs()
    resolved = resolve_mode_config(Path(args.config), test=args.test == "true")
    pretrained_checkpoint_dir = Path(args.pretrained_checkpoint_dir or resolved["pretrained_checkpoint_dir"])
    tissue_h5ad = Path(args.input_h5ad or resolved["tissue_h5ad"])
    replay_h5ad = Path(args.replay_input_h5ad or resolved["phase3_data_h5ad"])
    output_root = Path(args.output_dir or resolved["output_dir"])
    run_dirs = prepare_output_run_dir(output_root)
    resume_checkpoint = None if args.resume_checkpoint in (None, "", "null", "None") else Path(args.resume_checkpoint)
    phase3_checkpoint = resolve_phase3_checkpoint(args.phase3_checkpoint, resolved)

    print(f"[Phase 4] Starting tissue training. test_mode={resolved['test']}")
    print(f"[Phase 4] Loading tissue dataset from {tissue_h5ad}")
    print(f"[Phase 4] Output root: {output_root}")
    print(f"[Phase 4] Run directory: {run_dirs['run_dir']}")

    vocab_map = load_checkpoint_vocab(Path(resolved["vocab_path"]))
    datasets, gene_ids, selected_gene_names = load_tissue_inputs(tissue_h5ad, resolved, vocab_map)
    datasets["train"], replay_summary = add_replay_to_train_dataset(datasets["train"], replay_h5ad, selected_gene_names, resolved)

    device = torch.device("cuda" if resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    model, checkpoint_config = build_model(pretrained_checkpoint_dir, device)
    if phase3_checkpoint is not None and phase3_checkpoint.exists():
        print(f"[Phase 4] Loading Phase 3 initialization checkpoint: {phase3_checkpoint}")
        model.load_state_dict(torch.load(phase3_checkpoint, map_location=device), strict=False)
    if resume_checkpoint is not None:
        print(f"[Phase 4] Resuming from Phase 4 checkpoint: {resume_checkpoint}")
        model.load_state_dict(torch.load(resume_checkpoint, map_location=device), strict=False)

    train_loader = DataLoader(datasets["train"], batch_size=resolved["batch_size"], shuffle=True, num_workers=resolved["num_workers"])
    val_loader = DataLoader(datasets.get("validation", datasets["train"]), batch_size=resolved["batch_size"], shuffle=False, num_workers=resolved["num_workers"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=resolved["learning_rate"], weight_decay=resolved["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(resolved["amp"]) and device.type == "cuda")
    patience_raw = resolved.get("early_stopping_patience")
    early_stopping_patience = None if patience_raw in (None, "", "null", "None") else int(patience_raw)
    if early_stopping_patience is not None and early_stopping_patience <= 0:
        early_stopping_patience = None

    print(
        "[Phase 4] Training controls: "
        f"epochs={resolved['epochs']}, batch_size={resolved['batch_size']}, "
        f"early_stopping_patience={early_stopping_patience if early_stopping_patience is not None else 'disabled'}, "
        f"use_replay={replay_summary['use_replay']}, replay_cells={replay_summary['replay_cells']}."
    )

    best_val_mse = float("inf")
    best_epoch = -1
    wait = 0
    epoch_rows = []
    completed_epochs = 0
    early_stopped = False
    early_stop_reason = None

    for epoch in range(int(resolved["epochs"])):
        print(f"[Phase 4] Epoch {epoch + 1}/{resolved['epochs']} started.")
        model.train()
        total_train_loss = 0.0
        n_batches = 0
        gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
        for batch in train_loader:
            values = batch["values"].to(device)
            pert_flags = batch["pert_flags"].to(device)
            src = gene_id_tensor.unsqueeze(0).repeat(values.size(0), 1)
            padding_mask = torch.zeros_like(values, dtype=torch.bool, device=device)
            with torch.cuda.amp.autocast(enabled=bool(resolved["amp"]) and device.type == "cuda"):
                outputs = model(src, values, pert_flags, padding_mask, CLS=False, CCE=False, MVC=False, ECS=False)
                loss = F.mse_loss(outputs["mlm_output"], values)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            total_train_loss += loss.item()
            n_batches += 1

        train_mse = total_train_loss / max(n_batches, 1)
        val_mse, val_mae = evaluate_loader(val_loader, model, gene_ids, device)
        row = {"epoch": epoch + 1, "train_mse": train_mse, "val_mse": val_mse, "val_mae": val_mae}
        epoch_rows.append(row)
        completed_epochs = epoch + 1
        print(
            "[Phase 4] Epoch summary: "
            f"epoch={epoch + 1}, train_mse={train_mse:.6f}, val_mse={val_mse:.6f}, val_mae={val_mae:.6f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch + 1
            wait = 0
            torch.save(model.state_dict(), run_dirs["model_dir"] / "best_model.pt")
            print(f"[Phase 4] Best model updated at epoch {epoch + 1} with val_mse={val_mse:.6f}.")
        else:
            wait += 1
        if resolved["save_every_epoch"] and ((epoch + 1) % int(resolved["checkpoint_interval"]) == 0):
            torch.save(model.state_dict(), run_dirs["checkpoint_dir"] / f"epoch_{epoch + 1:05d}.pt")
            print(f"[Phase 4] Periodic checkpoint saved for epoch {epoch + 1}.")
        if early_stopping_patience is not None and wait >= early_stopping_patience:
            early_stopped = True
            early_stop_reason = f"Validation MSE did not improve for {wait} consecutive epochs after best epoch {best_epoch}."
            print(f"[Phase 4] Early stopping triggered at epoch {epoch + 1}. {early_stop_reason}")
            break

    torch.save(model.state_dict(), run_dirs["model_dir"] / "last_model.pt")
    epoch_metrics_path = run_dirs["result_dir"] / "epoch_metrics.csv"
    save_epoch_metrics(epoch_metrics_path, epoch_rows)
    generated_training_figures = plot_epoch_metrics(epoch_metrics_path, run_dirs["result_dir"])
    write_json(run_dirs["result_dir"] / "resolved_config.json", resolved)
    write_json(run_dirs["result_dir"] / "selected_genes.json", {"selected_gene_names": selected_gene_names})
    write_json(
        run_dirs["result_dir"] / "training_summary.json",
        {
            "best_epoch": best_epoch,
            "best_val_mse": best_val_mse,
            "device": str(device),
            "epochs_requested": int(resolved["epochs"]),
            "epochs_completed": completed_epochs,
            "early_stopping_patience": early_stopping_patience,
            "early_stopped": early_stopped,
            "early_stop_reason": early_stop_reason,
            "n_selected_genes": len(selected_gene_names),
            "splits": {split: len(dataset) for split, dataset in datasets.items()},
            "checkpoint_config": checkpoint_config,
            "pretrained_checkpoint_dir": str(pretrained_checkpoint_dir),
            "phase3_checkpoint": str(phase3_checkpoint) if phase3_checkpoint is not None else None,
            "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
            "run_dir": str(run_dirs["run_dir"]),
            "replay_summary": replay_summary,
            "training_figures": [str(path) for path in generated_training_figures],
        },
    )
    print(
        "[Phase 4] Training finished. "
        f"epochs_completed={completed_epochs}/{resolved['epochs']}, best_epoch={best_epoch}, best_val_mse={best_val_mse:.6f}."
    )
    append_phase4_log(f"Phase 4 tissue training scaffold finished a manual-run-ready training cycle in output dir {run_dirs['run_dir']}.")
    return {"best_epoch": best_epoch, "best_val_mse": best_val_mse, "run_dir": str(run_dirs["run_dir"])}


def main() -> int:
    """Entry point for Phase 4 training.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    train_model(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Continues scGPT adaptation from Phase 3 into patient-tissue data.
# - Supports optional replay from the Phase 3 perturbation dataset to reduce forgetting.
