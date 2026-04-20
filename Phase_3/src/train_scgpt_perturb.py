"""Train a perturbation-conditioned scGPT model for Phase 3.

Inputs:
    - External JSON config with `common`, `test_mode`, and `real_mode`.
    - Compact Phase 3 perturbation dataset.
    - Pretrained Phase 1 scGPT checkpoint.

Outputs:
    - Training metadata JSON.
    - Best and last checkpoint files.
    - Per-epoch metrics CSV/JSON.

Note:
    This script is meant to be run manually by the human user. The agent should
    not execute the full training process.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterator

import anndata as ad
import numpy as np
import torch
import torch.nn.functional as F
from scgpt.model.generation_model import TransformerGenerator
from scgpt.tokenizer.gene_tokenizer import GeneVocab
from scgpt.utils.util import load_pretrained
from torch import nn
from torch.utils.data import DataLoader, Dataset

from phase3_common import (
    DEFAULT_CONFIG_PATH,
    append_phase3_log,
    build_gene_id_array,
    choose_selected_genes,
    ensure_phase3_dirs,
    load_checkpoint_vocab,
    prepare_output_run_dir,
    resolve_mode_config,
    write_json,
)
from plot_phase3_results import plot_epoch_metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Train the Phase 3 scGPT perturbation model.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 3 JSON config.")
    parser.add_argument("--checkpoint-dir", default=None, help="Optional override for the pretrained scGPT checkpoint directory.")
    parser.add_argument("--input-h5ad", default=None, help="Optional override for the compact perturbation h5ad input.")
    parser.add_argument("--output-dir", default=None, help="Optional override for the shared training output root.")
    parser.add_argument("--resume-checkpoint", default=None, help="Optional checkpoint path for resumed Phase 3 training. Use `null` or omit for no resume.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode hyperparameters.")
    return parser.parse_args()


class PerturbationDataset(Dataset):
    """Simple cell-level perturbation dataset.

    Inputs:
        values: Expression matrix of shape `(cells, genes)`.
        pert_flags: Binary perturbation flags of shape `(cells, genes)`.
        labels: Perturbation labels per cell.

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
        """Return one sample.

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


def dense_matrix(adata: ad.AnnData, selected_var_names: list[str]) -> np.ndarray:
    """Extract a dense expression matrix for selected variables.

    Inputs:
        adata: Input AnnData.
        selected_var_names: Unique `adata.var_names` entries to keep.

    Returns:
        np.ndarray: Dense expression matrix.
    """
    view = adata[:, selected_var_names]
    matrix = view.X
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def build_perturbation_flags(adata: ad.AnnData, selected_var_names: list[str]) -> np.ndarray:
    """Build a binary perturbation-flag matrix.

    Inputs:
        adata: Input AnnData.
        selected_var_names: Ordered unique `adata.var_names` entries.

    Returns:
        np.ndarray: Binary flag matrix of shape `(cells, genes)`.
    """
    selected_gene_names = adata.var.loc[selected_var_names, "gene_name"].astype(str).tolist()
    gene_to_idx = {gene: idx for idx, gene in enumerate(selected_gene_names)}
    flags = np.zeros((adata.n_obs, len(selected_var_names)), dtype=np.int64)
    perturbations = adata.obs["perturbation_gene"].astype(str).tolist()
    for row_idx, perturbation in enumerate(perturbations):
        for token in perturbation.split("|"):
            token = token.strip()
            if token in gene_to_idx:
                flags[row_idx, gene_to_idx[token]] = 1
    return flags


def subset_adata_for_mode(adata: ad.AnnData, resolved: dict) -> ad.AnnData:
    """Apply mode-specific dataset caps.

    Inputs:
        adata: Input AnnData.
        resolved: Resolved config.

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


def load_training_inputs(input_h5ad: Path, resolved: dict, vocab_map: dict[str, int]) -> tuple[dict[str, PerturbationDataset], np.ndarray, list[str]]:
    """Load train/val/test datasets and mapped gene IDs.

    Inputs:
        input_h5ad: Compact Phase 3 dataset path.
        resolved: Resolved config.
        vocab_map: Vocabulary mapping.

    Returns:
        tuple[dict[str, PerturbationDataset], np.ndarray, list[str]]: Datasets,
        mapped gene IDs, and selected gene names.
    """
    adata = ad.read_h5ad(input_h5ad)
    adata = subset_adata_for_mode(adata, resolved)
    selected_var_names = choose_selected_genes(adata[adata.obs["split"] == "train"].copy(), resolved["max_seq_len"])
    selected_gene_names = adata.var.loc[selected_var_names, "gene_name"].astype(str).tolist()
    gene_ids = build_gene_id_array(selected_gene_names, vocab_map)
    keep_var_names = [var_name for var_name, gene_id in zip(selected_var_names, gene_ids) if gene_id >= 0]
    keep_gene_names = adata.var.loc[keep_var_names, "gene_name"].astype(str).tolist()
    gene_ids = build_gene_id_array(keep_gene_names, vocab_map)
    if len(keep_var_names) == 0:
        raise ValueError(
            "No genes from the compact perturbation dataset matched the checkpoint vocabulary. "
            "Please inspect `gene_name` and `id_in_vocab` in the prepared h5ad."
        )

    datasets = {}
    for split_name in ("train", "validation", "test"):
        split_adata = adata[adata.obs["split"].astype(str) == split_name].copy()
        if split_adata.n_obs == 0:
            continue
        values = dense_matrix(split_adata, keep_var_names)
        pert_flags = build_perturbation_flags(split_adata, keep_var_names)
        labels = split_adata.obs["perturbation_gene"].astype(str).tolist()
        datasets[split_name] = PerturbationDataset(values, pert_flags, labels)
    return datasets, gene_ids, keep_var_names


def build_model(checkpoint_dir: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Build a `TransformerGenerator` from the pretrained checkpoint.

    Inputs:
        checkpoint_dir: Pretrained checkpoint directory.
        device: Torch device.

    Returns:
        tuple[nn.Module, dict]: Model and checkpoint config.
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
    state_dict = torch.load(checkpoint_dir / "best_model.pt", map_location=device)
    load_pretrained(model, state_dict, verbose=False)
    model.to(device)
    return model, config


def iterate_batches(loader: DataLoader, model: nn.Module, gene_ids: np.ndarray, device: torch.device) -> Iterator[tuple[torch.Tensor, torch.Tensor, list[str]]]:
    """Yield predicted and target tensors for each batch.

    Inputs:
        loader: DataLoader.
        model: Perturbation model.
        gene_ids: Mapped vocabulary IDs.
        device: Torch device.

    Yields:
        tuple[torch.Tensor, torch.Tensor, list[str]]: Predictions, targets, and labels.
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
    """Evaluate mean MSE and MAE for one split.

    Inputs:
        loader: DataLoader.
        model: Perturbation model.
        gene_ids: Mapped vocabulary IDs.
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
    """Train the perturbation model.

    Inputs:
        args: Parsed CLI arguments.

    Returns:
        dict: Training summary.
    """
    ensure_phase3_dirs()
    resolved = resolve_mode_config(Path(args.config), test=args.test == "true")
    checkpoint_dir = Path(args.checkpoint_dir or resolved["checkpoint_dir"])
    input_h5ad = Path(args.input_h5ad or resolved["input_h5ad"])
    output_root = Path(args.output_dir or resolved["output_dir"])
    run_dirs = prepare_output_run_dir(output_root)
    resume_checkpoint = None if args.resume_checkpoint in (None, "", "null", "None") else Path(args.resume_checkpoint)

    print(f"[Phase 3] Starting perturbation training. test_mode={resolved['test']}")
    print(f"[Phase 3] Loading compact dataset from {input_h5ad}")
    print(f"[Phase 3] Output root: {output_root}")
    print(f"[Phase 3] Run directory: {run_dirs['run_dir']}")

    vocab_map = load_checkpoint_vocab(Path(resolved["vocab_path"]))
    datasets, gene_ids, selected_gene_names = load_training_inputs(input_h5ad, resolved, vocab_map)
    device = torch.device("cuda" if resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    model, checkpoint_config = build_model(checkpoint_dir, device)
    if resume_checkpoint is not None:
        print(f"[Phase 3] Resuming from checkpoint: {resume_checkpoint}")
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
        "[Phase 3] Training controls: "
        f"epochs={resolved['epochs']}, batch_size={resolved['batch_size']}, "
        f"early_stopping_patience={early_stopping_patience if early_stopping_patience is not None else 'disabled'}."
    )

    best_val_mse = float("inf")
    best_epoch = -1
    wait = 0
    epoch_rows = []
    completed_epochs = 0
    early_stopped = False
    early_stop_reason = None

    for epoch in range(int(resolved["epochs"])):
        print(f"[Phase 3] Epoch {epoch + 1}/{resolved['epochs']} started.")
        model.train()
        total_train_loss = 0.0
        n_batches = 0
        gene_id_tensor = torch.from_numpy(gene_ids).long().to(device)
        for step, batch in enumerate(train_loader):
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
        row = {
            "epoch": epoch + 1,
            "train_mse": train_mse,
            "val_mse": val_mse,
            "val_mae": val_mae,
        }
        epoch_rows.append(row)
        completed_epochs = epoch + 1
        print(
            "[Phase 3] Epoch summary: "
            f"epoch={epoch + 1}, train_mse={train_mse:.6f}, "
            f"val_mse={val_mse:.6f}, val_mae={val_mae:.6f}"
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch + 1
            wait = 0
            torch.save(model.state_dict(), run_dirs["model_dir"] / "best_model.pt")
            print(f"[Phase 3] Best model updated at epoch {epoch + 1} with val_mse={val_mse:.6f}.")
        else:
            wait += 1
        if resolved["save_every_epoch"] and ((epoch + 1) % int(resolved["checkpoint_interval"]) == 0):
            torch.save(model.state_dict(), run_dirs["checkpoint_dir"] / f"epoch_{epoch + 1:05d}.pt")
            print(f"[Phase 3] Periodic checkpoint saved for epoch {epoch + 1}.")
        if early_stopping_patience is not None and wait >= early_stopping_patience:
            early_stopped = True
            early_stop_reason = (
                f"Validation MSE did not improve for {wait} consecutive epochs "
                f"after the best epoch {best_epoch}."
            )
            print(f"[Phase 3] Early stopping triggered at epoch {epoch + 1}. {early_stop_reason}")
            break

    torch.save(model.state_dict(), run_dirs["model_dir"] / "last_model.pt")
    epoch_metrics_path = run_dirs["result_dir"] / "epoch_metrics.csv"
    save_epoch_metrics(epoch_metrics_path, epoch_rows)
    generated_training_figures = plot_epoch_metrics(epoch_metrics_path, run_dirs["result_dir"])
    write_json(run_dirs["result_dir"] / "resolved_config.json", resolved)
    write_json(run_dirs["result_dir"] / "selected_genes.json", {"selected_var_names": selected_gene_names})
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
            "checkpoint_dir": str(checkpoint_dir),
            "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint is not None else None,
            "run_dir": str(run_dirs["run_dir"]),
            "training_figures": [str(path) for path in generated_training_figures],
        },
    )
    print(
        "[Phase 3] Training finished. "
        f"epochs_completed={completed_epochs}/{resolved['epochs']}, "
        f"best_epoch={best_epoch}, best_val_mse={best_val_mse:.6f}."
    )
    append_phase3_log(f"Phase 3 training scaffold finished a manual-run-ready training cycle in output dir {run_dirs['run_dir']}.")
    return {"best_epoch": best_epoch, "best_val_mse": best_val_mse, "run_dir": str(run_dirs["run_dir"])}


def main() -> int:
    """Entry point for training.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    train_model(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
