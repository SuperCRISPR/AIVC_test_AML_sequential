"""Generate Phase 3 training and evaluation figures.

Inputs:
    - `metrics.csv`
    - `perturbation_metrics.csv`
    - `epoch_metrics.csv`

Outputs:
    - Model comparison bar plots.
    - Per-perturbation performance plots.
    - Per-epoch training metric curves.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Plot Phase 3 training or evaluation outputs.")
    parser.add_argument("--metrics-csv", default=None, help="Model-level metrics CSV.")
    parser.add_argument("--perturbation-metrics-csv", default=None, help="Per-perturbation metrics CSV.")
    parser.add_argument("--epoch-metrics-csv", default=None, help="Per-epoch training metrics CSV.")
    parser.add_argument("--output-dir", required=True, help="Directory for output figures.")
    return parser.parse_args()


def save_barplot(frame: pd.DataFrame, x: str, y: str, hue: str | None, title: str, output_path: Path) -> None:
    """Save a barplot figure.

    Inputs:
        frame: DataFrame to plot.
        x: X column.
        y: Y column.
        hue: Optional hue column.
        title: Plot title.
        output_path: Output PNG path.

    Outputs:
        None. Writes the figure.
    """
    plt.figure(figsize=(8, 5))
    sns.barplot(data=frame, x=x, y=y, hue=hue)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_epoch_metrics(epoch_metrics_csv: Path, output_dir: Path) -> list[Path]:
    """Plot all numeric per-epoch training metrics.

    Inputs:
        epoch_metrics_csv: CSV file produced by `train_scgpt_perturb.py`.
        output_dir: Directory where training-curve figures are written.

    Returns:
        list[Path]: Generated figure paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(epoch_metrics_csv)
    if "epoch" not in frame.columns:
        raise ValueError(f"`epoch` column is missing from {epoch_metrics_csv}.")

    metric_columns = [
        column
        for column in frame.columns
        if column != "epoch" and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if not metric_columns:
        raise ValueError(f"No numeric metric columns found in {epoch_metrics_csv}.")

    generated_paths: list[Path] = []
    long_frame = frame.melt(id_vars="epoch", value_vars=metric_columns, var_name="metric", value_name="value")
    combined_path = output_dir / "training_metrics_over_epochs.png"
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=long_frame, x="epoch", y="value", hue="metric", marker="o")
    plt.title("Phase 3 Training Metrics over Epochs")
    plt.tight_layout()
    plt.savefig(combined_path, dpi=150)
    plt.close()
    generated_paths.append(combined_path)

    for metric in metric_columns:
        metric_path = output_dir / f"{metric}_over_epochs.png"
        plt.figure(figsize=(7, 4))
        sns.lineplot(data=frame, x="epoch", y=metric, marker="o")
        plt.title(f"{metric} over Epochs")
        plt.tight_layout()
        plt.savefig(metric_path, dpi=150)
        plt.close()
        generated_paths.append(metric_path)

    return generated_paths


def plot_results(metrics_csv: Path, perturbation_metrics_csv: Path, output_dir: Path) -> None:
    """Create the Phase 3 result plots.

    Inputs:
        metrics_csv: Model-level metrics CSV.
        perturbation_metrics_csv: Per-perturbation metrics CSV.
        output_dir: Output directory.

    Outputs:
        None. Writes figure files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(metrics_csv)
    perturbation_metrics = pd.read_csv(perturbation_metrics_csv)

    for metric in ("mse", "mae", "pearson_mean_expression"):
        save_barplot(metrics, "model", metric, None, f"Phase 3 {metric}", output_dir / f"{metric}.png")

    top_perts = (
        perturbation_metrics.sort_values("cells", ascending=False)
        .groupby("model", group_keys=False)
        .head(20)
    )
    save_barplot(
        top_perts,
        "perturbation_gene",
        "pearson_delta_vs_ctrl",
        "model",
        "Top perturbations by delta correlation",
        output_dir / "top_perturbation_delta_corr.png",
    )


def main() -> int:
    """Entry point for plotting.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    output_dir = Path(args.output_dir)
    if args.epoch_metrics_csv is not None:
        plot_epoch_metrics(Path(args.epoch_metrics_csv), output_dir)
    if args.metrics_csv is not None and args.perturbation_metrics_csv is not None:
        plot_results(Path(args.metrics_csv), Path(args.perturbation_metrics_csv), output_dir)
    if args.epoch_metrics_csv is None and (args.metrics_csv is None or args.perturbation_metrics_csv is None):
        raise ValueError(
            "Provide either `--epoch-metrics-csv` for training curves or both "
            "`--metrics-csv` and `--perturbation-metrics-csv` for evaluation plots."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
