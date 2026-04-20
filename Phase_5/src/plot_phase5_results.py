"""Generate Phase 5 evaluation and heterogeneity figures.

Inputs:
    - Phase 5 metric and table outputs.

Outputs:
    - Cross-stage log-scale metric plots.
    - Top-20 perturbation heatmaps.
    - Patient and cell-state response heatmaps.
    - Distance-category boxplots.
    - PCA plots.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phase5_common import ensure_runtime_env

ensure_runtime_env()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage

from phase5_common import DEFAULT_CONFIG_PATH, FIGURE_ROOT, TABLE_ROOT, append_phase5_log, ensure_phase5_dirs, resolve_mode_config


sns.set_theme(style="whitegrid")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Plot Phase 5 results.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Phase 5 config path.")
    parser.add_argument("--test", default="false", choices=("true", "false"), help="Whether to use test-mode config.")
    return parser.parse_args()


def save_barplot(frame: pd.DataFrame, x: str, y: str, title: str, output_path: Path) -> None:
    """Save a basic barplot figure.

    Inputs:
        frame: Plot DataFrame.
        x: X column.
        y: Y column.
        title: Figure title.
        output_path: Output PNG path.

    Outputs:
        None. Writes the figure.
    """
    plt.figure(figsize=(8, 5))
    sns.barplot(data=frame, x=x, y=y)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def cluster_reorder(frame: pd.DataFrame) -> pd.DataFrame:
    """Reorder a matrix by hierarchical clustering on rows and columns.

    Inputs:
        frame: Input matrix.

    Returns:
        pd.DataFrame: Reordered matrix.
    """
    reordered = frame.copy()
    if reordered.shape[0] > 1:
        row_linkage = linkage(reordered.to_numpy(), method="average", metric="euclidean")
        reordered = reordered.iloc[leaves_list(row_linkage)]
    if reordered.shape[1] > 1:
        col_linkage = linkage(reordered.to_numpy().T, method="average", metric="euclidean")
        reordered = reordered.iloc[:, leaves_list(col_linkage)]
    return reordered


def save_heatmap(frame: pd.DataFrame, title: str, output_path: Path, clip_quantile: float | None = None, cluster: bool = False) -> None:
    """Save a heatmap figure with optional upper clipping.

    Inputs:
        frame: Heatmap matrix.
        title: Figure title.
        output_path: Output PNG path.
        clip_quantile: Optional quantile for value clipping.
        cluster: Whether to reorder rows and columns by hierarchical clustering.

    Outputs:
        None. Writes the figure.
    """
    plot_frame = frame.copy()
    if cluster and not plot_frame.empty:
        plot_frame = cluster_reorder(plot_frame)
    if clip_quantile is not None and plot_frame.size > 0:
        upper = float(np.quantile(plot_frame.to_numpy().reshape(-1), clip_quantile))
        plot_frame = plot_frame.clip(upper=upper)
    plt.figure(figsize=(max(8, 0.45 * plot_frame.shape[1]), max(6, 0.35 * plot_frame.shape[0])))
    sns.heatmap(plot_frame, cmap="viridis")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_phase5(config_path: Path, test: bool) -> list[Path]:
    """Generate Phase 5 result figures.

    Inputs:
        config_path: Phase 5 config path.
        test: Whether to use test-mode config.

    Returns:
        list[Path]: Generated figure paths.
    """
    ensure_phase5_dirs()
    resolved = resolve_mode_config(config_path, test=test)
    clip_quantile = float(resolved.get("heatmap_clip_quantile", 0.95))
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    tissue_metrics = pd.read_csv(TABLE_ROOT.parent / "metrics" / "cross_stage_tissue_metrics.csv")
    retention_metrics = pd.read_csv(TABLE_ROOT.parent / "metrics" / "cross_stage_retention_metrics.csv")
    top20_delta = pd.read_csv(TABLE_ROOT / "top20_retention_delta.csv")
    pairwise_path = TABLE_ROOT / "patient_state_pairwise_distances.csv"
    pairwise = pd.read_csv(pairwise_path) if pairwise_path.exists() and pairwise_path.stat().st_size > 1 else pd.DataFrame()

    for metric in ("log10_mse", "log10_mae", "pearson_mean_expression"):
        output_path = FIGURE_ROOT / f"cross_stage_tissue_{metric}.png"
        save_barplot(tissue_metrics, "model", metric, f"Phase 5 Tissue {metric}", output_path)
        generated.append(output_path)
        output_path = FIGURE_ROOT / f"cross_stage_retention_{metric}.png"
        save_barplot(retention_metrics, "model", metric, f"Phase 5 Retention {metric}", output_path)
        generated.append(output_path)

    top20_heatmap = (
        top20_delta.set_index("perturbation_gene")[["mse_ratio_phase4_over_phase3", "mae_ratio_phase4_over_phase3", "delta_pearson_delta_vs_ctrl", "delta_topk_delta_overlap"]]
        .sort_values("mse_ratio_phase4_over_phase3", ascending=False)
    )
    output_path = FIGURE_ROOT / "top20_retention_delta_heatmap.png"
    save_heatmap(top20_heatmap, "Top-20 Perturbation Retention Delta", output_path, clip_quantile=clip_quantile, cluster=True)
    generated.append(output_path)

    for model_name in ("phase3_perturb_finetuned", "phase4_tissue_adapted"):
        patient_matrix_path = TABLE_ROOT / f"{model_name}_patient_response_norm_matrix.csv"
        patient_state_matrix_path = TABLE_ROOT / f"{model_name}_patient_state_response_norm_matrix.csv"
        patient_pca_path = TABLE_ROOT / f"{model_name}_patient_response_pca.csv"
        patient_state_pca_path = TABLE_ROOT / f"{model_name}_patient_state_response_pca.csv"
        patient_matrix = pd.read_csv(patient_matrix_path, index_col=0) if patient_matrix_path.exists() and patient_matrix_path.stat().st_size > 1 else pd.DataFrame()
        patient_state_matrix = pd.read_csv(patient_state_matrix_path, index_col=0) if patient_state_matrix_path.exists() and patient_state_matrix_path.stat().st_size > 1 else pd.DataFrame()
        patient_pca = pd.read_csv(patient_pca_path) if patient_pca_path.exists() and patient_pca_path.stat().st_size > 1 else pd.DataFrame()
        patient_state_pca = pd.read_csv(patient_state_pca_path) if patient_state_pca_path.exists() and patient_state_pca_path.stat().st_size > 1 else pd.DataFrame()

        if not patient_matrix.empty:
            output_path = FIGURE_ROOT / f"{model_name}_patient_response_norm_heatmap.png"
            save_heatmap(patient_matrix, f"{model_name} Patient Response Norm Heatmap", output_path, clip_quantile=clip_quantile, cluster=True)
            generated.append(output_path)

        if not patient_state_matrix.empty:
            output_path = FIGURE_ROOT / f"{model_name}_patient_state_response_norm_heatmap.png"
            save_heatmap(patient_state_matrix, f"{model_name} Patient-State Response Norm Heatmap", output_path, clip_quantile=clip_quantile, cluster=True)
            generated.append(output_path)

        if not patient_pca.empty:
            plt.figure(figsize=(7, 5))
            sns.scatterplot(data=patient_pca, x="pc1", y="pc2", hue="patient_id", style="perturbation_gene", s=60)
            plt.title(f"{model_name} Patient Response PCA\nColor = patient_id, Marker = perturbation_gene")
            plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=7, title_fontsize=8, ncol=2)
            plt.tight_layout()
            output_path = FIGURE_ROOT / f"{model_name}_patient_response_pca.png"
            plt.savefig(output_path, dpi=180)
            plt.close()
            generated.append(output_path)

        if not patient_state_pca.empty:
            plt.figure(figsize=(8, 6))
            sns.scatterplot(data=patient_state_pca, x="pc1", y="pc2", hue="patient_id", style="analysis_state", s=60)
            plt.title(f"{model_name} Patient-State Response PCA\nColor = patient_id, Marker = analysis_state")
            plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, fontsize=7, title_fontsize=8, ncol=2)
            plt.tight_layout()
            output_path = FIGURE_ROOT / f"{model_name}_patient_state_response_pca.png"
            plt.savefig(output_path, dpi=180)
            plt.close()
            generated.append(output_path)

    if not pairwise.empty and "category" in pairwise.columns:
        pairwise_plot = pairwise[pairwise["category"].isin(["same_patient_diff_state", "diff_patient_same_state", "diff_patient_diff_state"])].copy()
        if not pairwise_plot.empty:
            plt.figure(figsize=(8, 5))
            sns.boxplot(data=pairwise_plot, x="category", y="euclidean_distance", hue="model")
            plt.yscale("log")
            plt.title("Response Distance by Patient/State Category")
            plt.xticks(rotation=20, ha="right")
            plt.tight_layout()
            output_path = FIGURE_ROOT / "pairwise_distance_category_boxplot.png"
            plt.savefig(output_path, dpi=180)
            plt.close()
            generated.append(output_path)

    append_phase5_log(f"Generated {len(generated)} Phase 5 figure(s) under {FIGURE_ROOT}.")
    return generated


def main() -> int:
    """Entry point for Phase 5 plotting.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    generated = plot_phase5(Path(args.config), test=args.test == "true")
    print(f"[Phase 5] Generated {len(generated)} figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Produces log-scale cross-stage metric figures and Phase 5 heterogeneity plots.
# - Applies clipped heatmap scaling so large Phase 1 error values do not dominate the figures.
