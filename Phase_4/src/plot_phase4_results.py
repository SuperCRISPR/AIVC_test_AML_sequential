"""Generate Phase 4 training and evaluation figures.

Inputs:
    - Tissue metrics CSV
    - Patient metrics CSV
    - Retention summary CSV
    - Epoch metrics CSV

Outputs:
    - Model comparison plots
    - Patient-level comparison plots
    - Retention plots
    - Training metric curves
"""

from __future__ import annotations

import argparse
from pathlib import Path

from phase4_common import ensure_runtime_env

ensure_runtime_env()

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Plot Phase 4 training or evaluation outputs.")
    parser.add_argument("--tissue-metrics-csv", default=None, help="Model-level tissue metrics CSV.")
    parser.add_argument("--patient-metrics-csv", default=None, help="Per-patient metrics CSV.")
    parser.add_argument("--retention-summary-csv", default=None, help="Retention summary CSV.")
    parser.add_argument("--epoch-metrics-csv", default=None, help="Per-epoch training metrics CSV.")
    parser.add_argument("--output-dir", required=True, help="Output figure directory.")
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
        None. Writes the figure file.
    """
    plt.figure(figsize=(8, 5))
    sns.barplot(data=frame, x=x, y=y, hue=hue)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_epoch_metrics(epoch_metrics_csv: Path, output_dir: Path) -> list[Path]:
    """Plot numeric per-epoch training metrics.

    Inputs:
        epoch_metrics_csv: CSV file produced by `train_scgpt_tissue.py`.
        output_dir: Output figure directory.

    Returns:
        list[Path]: Generated figure paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(epoch_metrics_csv)
    if "epoch" not in frame.columns:
        raise ValueError(f"`epoch` column is missing from {epoch_metrics_csv}.")

    metric_columns = [column for column in frame.columns if column != "epoch" and pd.api.types.is_numeric_dtype(frame[column])]
    if not metric_columns:
        raise ValueError(f"No numeric metric columns found in {epoch_metrics_csv}.")

    generated_paths: list[Path] = []
    long_frame = frame.melt(id_vars="epoch", value_vars=metric_columns, var_name="metric", value_name="value")
    combined_path = output_dir / "training_metrics_over_epochs.png"
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=long_frame, x="epoch", y="value", hue="metric", marker="o")
    plt.title("Phase 4 Training Metrics over Epochs")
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


def plot_results(
    tissue_metrics_csv: Path | None,
    patient_metrics_csv: Path | None,
    retention_summary_csv: Path | None,
    output_dir: Path,
) -> list[Path]:
    """Create Phase 4 evaluation plots.

    Inputs:
        tissue_metrics_csv: Model-level tissue metrics CSV or `None`.
        patient_metrics_csv: Patient-level metrics CSV or `None`.
        retention_summary_csv: Retention summary CSV or `None`.
        output_dir: Output figure directory.

    Returns:
        list[Path]: Generated figure paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_paths: list[Path] = []

    if tissue_metrics_csv is not None and tissue_metrics_csv.exists():
        tissue_metrics = pd.read_csv(tissue_metrics_csv)
        for metric in ("mse", "mae", "pearson_mean_expression"):
            output_path = output_dir / f"tissue_{metric}.png"
            save_barplot(tissue_metrics, "model", metric, None, f"Phase 4 Tissue {metric}", output_path)
            generated_paths.append(output_path)

    if patient_metrics_csv is not None and patient_metrics_csv.exists():
        patient_metrics = pd.read_csv(patient_metrics_csv)
        top_patients = patient_metrics.sort_values("cells", ascending=False).head(20)
        output_path = output_dir / "patient_pearson_mean_expression.png"
        save_barplot(
            top_patients,
            "patient_id",
            "pearson_mean_expression",
            "model",
            "Top Patients by Mean-Expression Correlation",
            output_path,
        )
        generated_paths.append(output_path)

    if retention_summary_csv is not None and retention_summary_csv.exists():
        retention = pd.read_csv(retention_summary_csv)
        for metric in ("mse", "mae", "pearson_mean_expression"):
            output_path = output_dir / f"retention_{metric}.png"
            save_barplot(retention, "model", metric, None, f"Phase 4 Retention {metric}", output_path)
            generated_paths.append(output_path)

    return generated_paths


def main() -> int:
    """Entry point for Phase 4 plotting.

    Returns:
        int: Process exit code.
    """
    args = parse_args()
    output_dir = Path(args.output_dir)
    generated = []
    if args.epoch_metrics_csv is not None:
        generated.extend(plot_epoch_metrics(Path(args.epoch_metrics_csv), output_dir))
    if args.tissue_metrics_csv is not None or args.patient_metrics_csv is not None or args.retention_summary_csv is not None:
        generated.extend(
            plot_results(
                Path(args.tissue_metrics_csv) if args.tissue_metrics_csv is not None else None,
                Path(args.patient_metrics_csv) if args.patient_metrics_csv is not None else None,
                Path(args.retention_summary_csv) if args.retention_summary_csv is not None else None,
                output_dir,
            )
        )
    if not generated:
        raise ValueError("Provide at least one metrics CSV or an epoch metrics CSV for plotting.")
    print(f"[Phase 4] Generated {len(generated)} figure(s) in {output_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# File summary:
# - Plots training curves, tissue-evaluation comparisons, patient-level results,
#   and Phase 4 retention summaries.
