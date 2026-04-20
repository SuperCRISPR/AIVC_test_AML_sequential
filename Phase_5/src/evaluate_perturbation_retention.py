"""Evaluate perturbation retention across Phase 1, Phase 3, and Phase 4.

Inputs:
    - Phase 5 config JSON.
    - Phase 3 compact perturbation dataset.
    - Phase 1, Phase 3, and Phase 4 checkpoints.

Outputs:
    - Cross-stage perturbation retention metrics.
    - Full perturbation-level metric table.
    - Top-20 perturbation summaries and retention deltas.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

from phase5_common import ensure_runtime_env

ensure_runtime_env()

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch.utils.data import DataLoader

from phase5_common import (
    DEFAULT_CONFIG_PATH,
    METRIC_ROOT,
    REPORT_ROOT,
    TABLE_ROOT,
    append_phase5_log,
    ensure_phase5_dirs,
    resolve_mode_config,
    write_json,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Evaluate perturbation retention across Phase 1, 3, and 4.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode overrides.")
    return parser.parse_args()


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


def evaluate_retention(config_path: Path, test: bool) -> dict:
    """Evaluate perturbation retention in a serial low-memory manner.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode overrides.

    Returns:
        dict: Retention summary.
    """
    ensure_phase5_dirs()
    resolved = resolve_mode_config(config_path, test=test)

    existing_retention_summary = Path(resolved["phase4_eval_dir"]) / "retention_summary.csv"
    existing_retention_phase3 = Path(resolved["phase4_eval_dir"]) / "retention_phase3" / "perturbation_metrics.csv"
    existing_retention_phase4 = Path(resolved["phase4_eval_dir"]) / "retention_phase4" / "perturbation_metrics.csv"
    if existing_retention_summary.exists() and existing_retention_phase3.exists() and existing_retention_phase4.exists():
        summary_frame = pd.read_csv(existing_retention_summary).copy()
        summary_frame["model"] = summary_frame["model"].replace({"phase3_finetuned": "phase3_perturb_finetuned"})
        summary_frame["log10_mse"] = summary_frame["mse"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))
        summary_frame["log10_mae"] = summary_frame["mae"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))

        ret3 = pd.read_csv(existing_retention_phase3).copy()
        ret4 = pd.read_csv(existing_retention_phase4).copy()
        ret3["model"] = ret3["model"].replace({"frozen_pretrained": "phase1_frozen", "finetuned": "phase3_perturb_finetuned"})
        ret4["model"] = ret4["model"].replace({"frozen_pretrained": "phase1_frozen", "finetuned": "phase4_tissue_adapted"})
        perturb_frame = pd.concat(
            [
                ret3[ret3["model"] == "phase3_perturb_finetuned"],
                ret4[ret4["model"] == "phase4_tissue_adapted"],
                ret4[ret4["model"] == "phase1_frozen"],
            ],
            axis=0,
            ignore_index=True,
        )
        perturb_frame["log10_mse"] = perturb_frame["mse"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))
        perturb_frame["log10_mae"] = perturb_frame["mae"].astype(float).map(lambda value: float(np.log10(max(value, 1e-12))))

        input_adata = ad.read_h5ad(resolved["phase3_data_h5ad"])
        perturbation_counts = input_adata.obs["perturbation_gene"].astype(str).value_counts()
        top_n = int(resolved["top_perturbations"])
        top_single = perturbation_counts[
            perturbation_counts.index.map(lambda x: ("|" not in x) and x not in {"none", "control"})
        ].head(top_n)
        top_perturbations = top_single.index.tolist()
        pd.DataFrame({"perturbation_gene": top_perturbations, "cells": top_single.values}).to_csv(
            TABLE_ROOT / "top20_selected_perturbations.csv",
            index=False,
        )

        summary_frame.to_csv(METRIC_ROOT / "cross_stage_retention_metrics.csv", index=False)
        perturb_frame.to_csv(TABLE_ROOT / "cross_stage_perturbation_metrics.csv", index=False)
        top20_frame = perturb_frame[perturb_frame["perturbation_gene"].isin(top_perturbations)].copy()
        top20_frame.to_csv(TABLE_ROOT / "top20_perturbation_metrics.csv", index=False)

        phase3_top = top20_frame[top20_frame["model"] == "phase3_perturb_finetuned"].copy()
        phase4_top = top20_frame[top20_frame["model"] == "phase4_tissue_adapted"].copy()
        merged = phase3_top.merge(
            phase4_top,
            on="perturbation_gene",
            suffixes=("_phase3", "_phase4"),
        )
        merged["mse_ratio_phase4_over_phase3"] = merged["mse_phase4"] / merged["mse_phase3"]
        merged["mae_ratio_phase4_over_phase3"] = merged["mae_phase4"] / merged["mae_phase3"]
        merged["delta_pearson_delta_vs_ctrl"] = merged["pearson_delta_vs_ctrl_phase4"] - merged["pearson_delta_vs_ctrl_phase3"]
        merged["delta_topk_delta_overlap"] = merged["topk_delta_overlap_phase4"] - merged["topk_delta_overlap_phase3"]
        merged = merged.sort_values("mse_ratio_phase4_over_phase3", ascending=False)
        merged.to_csv(TABLE_ROOT / "top20_retention_delta.csv", index=False)

        summary = {
            "n_test_cells": None,
            "selected_genes": None,
            "top_perturbations": top_perturbations,
            "models": summary_frame.to_dict(orient="records"),
            "source": "reused_phase4_retention_eval",
        }
        write_json(REPORT_ROOT / "cross_stage_retention_summary.json", summary)
        append_phase5_log("Reused existing Phase 4 retention outputs for Phase 5 retention metrics and top-20 summaries.")
        return summary

    phase3_src = (Path(__file__).resolve().parents[2] / "Phase_3" / "src").resolve()
    if str(phase3_src) not in sys.path:
        sys.path.insert(0, str(phase3_src))
    import evaluate_scgpt_perturb as phase3_eval_module
    from train_scgpt_perturb import load_training_inputs as phase3_load_training_inputs
    from phase3_common import load_checkpoint_vocab as phase3_load_vocab, resolve_mode_config as phase3_resolve_mode_config

    phase3_resolved = phase3_resolve_mode_config(Path(resolved["phase3_config_path"]), test=test)
    phase3_device = torch.device("cuda" if phase3_resolved["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    vocab_map = phase3_load_vocab(Path(phase3_resolved["vocab_path"]))
    datasets, gene_ids, selected_gene_names = phase3_load_training_inputs(
        Path(resolved["phase3_data_h5ad"]),
        phase3_resolved,
        vocab_map,
    )
    batch_size = min(int(resolved["retention_batch_size"]), int(phase3_resolved["batch_size"]))
    test_loader = DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, num_workers=phase3_resolved["num_workers"])

    input_adata = ad.read_h5ad(resolved["phase3_data_h5ad"])
    perturbation_counts = input_adata.obs["perturbation_gene"].astype(str).value_counts()
    top_n = int(resolved["top_perturbations"])
    top_single = perturbation_counts[
        perturbation_counts.index.map(lambda x: ("|" not in x) and x not in {"none", "control"})
    ].head(top_n)
    top_perturbations = top_single.index.tolist()
    pd.DataFrame({"perturbation_gene": top_perturbations, "cells": top_single.values}).to_csv(
        TABLE_ROOT / "top20_selected_perturbations.csv",
        index=False,
    )

    control_subset = input_adata[input_adata.obs["condition"].astype(str) == "ctrl"].copy()
    if control_subset.n_obs == 0:
        control_subset = input_adata[input_adata.obs["split"].astype(str) == "train"].copy()
    control_values = phase3_eval_module.dense_matrix(control_subset, selected_gene_names)
    control_mean = control_values.mean(axis=0)

    model_specs = [
        ("phase1_frozen", Path(resolved["pretrained_checkpoint_dir"]) / "best_model.pt"),
        ("phase3_perturb_finetuned", Path(resolved["phase3_checkpoint"])),
        ("phase4_tissue_adapted", Path(resolved["phase4_checkpoint"])),
    ]
    summary_rows = []
    perturb_rows = []
    for model_name, state_path in model_specs:
        print(f"[Phase 5] Evaluating perturbation retention for {model_name}.")
        model = phase3_eval_module.build_model_from_state(Path(resolved["pretrained_checkpoint_dir"]), state_path, phase3_device)
        pred, truth, labels = phase3_eval_module.predict_dataset(model, test_loader, gene_ids, phase3_device)
        mse = float(np.mean((pred - truth) ** 2))
        mae = float(np.mean(np.abs(pred - truth)))
        mean_corr = pearsonr(pred.mean(axis=0), truth.mean(axis=0))[0] if np.std(pred.mean(axis=0)) > 0 and np.std(truth.mean(axis=0)) > 0 else 0.0
        summary_rows.append(
            {
                "model": model_name,
                "mse": mse,
                "mae": mae,
                "pearson_mean_expression": float(mean_corr),
                "log10_mse": float(np.log10(max(mse, 1e-12))),
                "log10_mae": float(np.log10(max(mae, 1e-12))),
            }
        )
        per_pert_rows = phase3_eval_module.per_perturbation_metrics(pred, truth, labels, control_mean)
        for row in per_pert_rows:
            row["model"] = model_name
            row["log10_mse"] = float(np.log10(max(row["mse"], 1e-12)))
            row["log10_mae"] = float(np.log10(max(row["mae"], 1e-12)))
        perturb_rows.extend(per_pert_rows)
        release_memory(model, pred, truth, labels)

    summary_frame = pd.DataFrame(summary_rows)
    perturb_frame = pd.DataFrame(perturb_rows)
    summary_frame.to_csv(METRIC_ROOT / "cross_stage_retention_metrics.csv", index=False)
    perturb_frame.to_csv(TABLE_ROOT / "cross_stage_perturbation_metrics.csv", index=False)

    top20_frame = perturb_frame[perturb_frame["perturbation_gene"].isin(top_perturbations)].copy()
    top20_frame.to_csv(TABLE_ROOT / "top20_perturbation_metrics.csv", index=False)

    phase3_top = top20_frame[top20_frame["model"] == "phase3_perturb_finetuned"].copy()
    phase4_top = top20_frame[top20_frame["model"] == "phase4_tissue_adapted"].copy()
    merged = phase3_top.merge(
        phase4_top,
        on="perturbation_gene",
        suffixes=("_phase3", "_phase4"),
    )
    merged["mse_ratio_phase4_over_phase3"] = merged["mse_phase4"] / merged["mse_phase3"]
    merged["mae_ratio_phase4_over_phase3"] = merged["mae_phase4"] / merged["mae_phase3"]
    merged["delta_pearson_delta_vs_ctrl"] = merged["pearson_delta_vs_ctrl_phase4"] - merged["pearson_delta_vs_ctrl_phase3"]
    merged["delta_topk_delta_overlap"] = merged["topk_delta_overlap_phase4"] - merged["topk_delta_overlap_phase3"]
    merged = merged.sort_values("mse_ratio_phase4_over_phase3", ascending=False)
    merged.to_csv(TABLE_ROOT / "top20_retention_delta.csv", index=False)

    summary = {
        "n_test_cells": int(len(datasets["test"])),
        "selected_genes": int(len(selected_gene_names)),
        "top_perturbations": top_perturbations,
        "models": summary_rows,
    }
    write_json(REPORT_ROOT / "cross_stage_retention_summary.json", summary)
    append_phase5_log("Completed Phase 5 perturbation-retention evaluation.")
    return summary


def main() -> int:
    """Entry point for Phase 5 perturbation-retention evaluation.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    summary = evaluate_retention(Path(args.config), test=args.test == "true")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Re-evaluates perturbation retention across Phase 1, Phase 3, and Phase 4.
# - Produces full perturbation tables and a focused top-20 perturbation retention summary.
