"""Minimal checkpoint-backed scGPT smoke test for Phase 1.

Usage:
    python run_scgpt_smoke_test.py --checkpoint-dir <dir> --output-dir <dir>

Inputs:
    --checkpoint-dir: Directory containing pretrained checkpoint files.
    --input-h5ad: Optional `.h5ad` file. If omitted, a toy `AnnData` object is generated.
    --output-dir: Directory where smoke-test outputs are written.

Outputs:
    - smoke_test_summary.json
    - smoke_test_summary.txt
    - smoke_test_embedding.npy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scgpt.tasks.cell_emb import embed_data


REQUIRED_CHECKPOINT_FILES = ("args.json", "best_model.pt", "vocab.json")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Run a minimal scGPT smoke test.")
    parser.add_argument("--checkpoint-dir", required=True, help="Directory with scGPT checkpoint files.")
    parser.add_argument("--input-h5ad", default=None, help="Optional input AnnData file.")
    parser.add_argument("--output-dir", required=True, help="Directory for smoke-test outputs.")
    return parser.parse_args()


def load_or_create_adata(input_h5ad: str | None, checkpoint_dir: Path) -> ad.AnnData:
    """Load a provided AnnData file or create a toy dataset.

    Args:
        input_h5ad: Optional input file path.
        checkpoint_dir: Checkpoint directory with `vocab.json`.

    Returns:
        ad.AnnData: AnnData object for smoke testing.
    """
    if input_h5ad:
        return ad.read_h5ad(input_h5ad)

    vocab_path = checkpoint_dir / "vocab.json"
    vocab_map = json.loads(vocab_path.read_text(encoding="utf-8"))
    reserved_tokens = {"<pad>", "<cls>", "<eoc>"}
    gene_names = [token for token in vocab_map.keys() if token not in reserved_tokens][:64]
    if len(gene_names) < 16:
        raise ValueError("Checkpoint vocabulary does not contain enough gene tokens for a smoke test.")

    matrix = np.random.default_rng(seed=7).poisson(1.5, size=(8, 16)).astype(np.float32)
    matrix = np.random.default_rng(seed=7).poisson(1.5, size=(8, len(gene_names))).astype(np.float32)
    obs = pd.DataFrame(
        {
            "dataset_id": ["toy_scgpt"] * 8,
            "source_type": ["synthetic"] * 8,
            "sample_id": [f"sample_{idx}" for idx in range(8)],
            "patient_id": ["NA"] * 8,
            "cell_line_id": ["NA"] * 8,
            "condition": ["baseline"] * 8,
            "perturbation_gene": ["control"] * 8,
            "sgRNA": ["control"] * 8,
            "cell_label": ["toy_cell"] * 8,
            "split": ["test"] * 8,
        }
    )
    var = pd.DataFrame({"gene_name": gene_names, "feature_name": gene_names, "feature_id": gene_names}, index=gene_names)
    return ad.AnnData(X=matrix, obs=obs, var=var)


def validate_checkpoint_dir(checkpoint_dir: Path) -> tuple[bool, list[str]]:
    """Validate checkpoint directory contents.

    Args:
        checkpoint_dir: Candidate checkpoint directory.

    Returns:
        tuple[bool, list[str]]: Validation status and missing files.
    """
    missing = [filename for filename in REQUIRED_CHECKPOINT_FILES if not (checkpoint_dir / filename).exists()]
    return len(missing) == 0, missing


def run_embedding_smoke_test(adata: ad.AnnData, checkpoint_dir: Path) -> tuple[np.ndarray, str]:
    """Run a real scGPT embedding pass.

    Args:
        adata: Input AnnData.
        checkpoint_dir: Directory containing a scGPT checkpoint.

    Returns:
        tuple[np.ndarray, str]: Cell embedding matrix and effective device name.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedded = embed_data(
        adata_or_file=adata,
        model_dir=checkpoint_dir,
        gene_col="feature_name",
        batch_size=4,
        device=device,
        use_fast_transformer=False,
    )
    return np.asarray(embedded.obsm["X_scGPT"]), device


def build_summary(
    checkpoint_dir: Path,
    adata: ad.AnnData,
    checkpoint_ok: bool,
    missing_files: list[str],
    embedding: np.ndarray | None,
    device: str | None,
) -> dict:
    """Build smoke-test summary information.

    Args:
        checkpoint_dir: Checkpoint directory.
        adata: AnnData used in the test.
        checkpoint_ok: Whether required files were found.
        missing_files: Missing checkpoint files.
        embedding: Embedded cell matrix when the run succeeds.
        device: Effective execution device.

    Returns:
        dict: Summary content.
    """
    matrix = adata.X
    mean_expression = float(np.asarray(matrix).mean())
    total_counts = np.asarray(matrix).sum(axis=1).tolist()
    gene_overlap = int(adata.n_vars)
    embedding_shape = list(embedding.shape) if embedding is not None else None
    embedding_norm_mean = (
        float(np.linalg.norm(embedding, axis=1).mean()) if embedding is not None else None
    )

    return {
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_valid": checkpoint_ok,
        "missing_checkpoint_files": missing_files,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "gene_overlap_estimate": gene_overlap,
        "matrix_mean_expression": mean_expression,
        "cell_total_counts": total_counts,
        "embedding_shape": embedding_shape,
        "embedding_norm_mean": embedding_norm_mean,
        "device_used": device,
        "status": "passed" if embedding is not None else "blocked_checkpoint_missing",
        "notes": "This smoke test validates a real scGPT checkpoint load and embedding pass.",
    }


def write_summary(summary: dict, output_dir: Path, embedding: np.ndarray | None) -> None:
    """Write smoke-test reports to disk.

    Args:
        summary: Smoke-test summary.
        output_dir: Output directory.
        embedding: Embedded cell matrix when available.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "smoke_test_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    text_lines = [
        f"Status: {summary['status']}",
        f"Checkpoint valid: {summary['checkpoint_valid']}",
        f"Cells: {summary['n_cells']}",
        f"Genes: {summary['n_genes']}",
        f"Gene overlap estimate: {summary['gene_overlap_estimate']}",
        f"Device used: {summary['device_used']}",
        f"Embedding shape: {summary['embedding_shape']}",
        f"Mean expression: {summary['matrix_mean_expression']:.4f}",
        f"Missing files: {', '.join(summary['missing_checkpoint_files']) if summary['missing_checkpoint_files'] else 'none'}",
        f"Notes: {summary['notes']}",
    ]
    (output_dir / "smoke_test_summary.txt").write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    if embedding is not None:
        np.save(output_dir / "smoke_test_embedding.npy", embedding)


def main() -> int:
    """Run the smoke test and persist outputs.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    checkpoint_dir = Path(args.checkpoint_dir)
    output_dir = Path(args.output_dir)

    checkpoint_ok, missing_files = validate_checkpoint_dir(checkpoint_dir)
    if not checkpoint_ok:
        adata = ad.AnnData(X=np.zeros((0, 0), dtype=np.float32))
        summary = build_summary(checkpoint_dir, adata, checkpoint_ok, missing_files, None, None)
        write_summary(summary, output_dir, None)
        return 1

    adata = load_or_create_adata(args.input_h5ad, checkpoint_dir)
    embedding, device = run_embedding_smoke_test(adata, checkpoint_dir)
    summary = build_summary(checkpoint_dir, adata, checkpoint_ok, missing_files, embedding, device)
    write_summary(summary, output_dir, embedding)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
