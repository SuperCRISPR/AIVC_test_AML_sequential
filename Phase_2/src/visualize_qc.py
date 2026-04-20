"""Generate QC and readiness visualizations for Phase 2 outputs.

Inputs:
    Processed `.h5ad` files from `Phase_2/artifacts/processed/`.

Outputs:
    PNG figures and summary tables under `Phase_2/artifacts/figures/` and
    `Phase_2/artifacts/tables/`.
"""

from __future__ import annotations

import argparse
import json

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns

from phase2_common import DATASET_SPECS, FIGURE_ROOT, MANIFEST_ROOT, TABLE_ROOT, append_log, infer_gene_overlap_ratio, load_scgpt_vocab


sns.set_theme(style="whitegrid")


def save_histogram(frame: pd.DataFrame, column: str, title: str, output_path) -> None:
    """Save a histogram figure.

    Inputs:
        frame: DataFrame containing the column.
        column: Column to plot.
        title: Figure title.
        output_path: Output file path.

    Outputs:
        None. Writes the figure.
    """
    if column not in frame.columns or frame.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.histplot(frame[column], bins=40)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_barplot(series: pd.Series, title: str, output_path) -> None:
    """Save a barplot figure.

    Inputs:
        series: Series of counts.
        title: Figure title.
        output_path: Output path.

    Outputs:
        None. Writes the figure.
    """
    if series.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.barplot(x=series.index.astype(str), y=series.values)
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_embedding_plot(adata: ad.AnnData, color: str, title: str, output_path) -> None:
    """Generate and save a UMAP plot when feasible.

    Inputs:
        adata: Input AnnData.
        color: Observation column used for coloring.
        title: Plot title.
        output_path: Output file path.

    Outputs:
        None. Writes the figure when embedding is feasible.
    """
    if adata.n_obs < 20 or adata.n_vars < 20 or color not in adata.obs.columns:
        return

    plot_adata = adata.copy()
    if plot_adata.n_obs > 5000:
        plot_adata = plot_adata[:5000].copy()

    sc.pp.highly_variable_genes(plot_adata, n_top_genes=min(2000, plot_adata.n_vars - 1), flavor="seurat", inplace=True)
    hv_mask = plot_adata.var["highly_variable"] if "highly_variable" in plot_adata.var else None
    if hv_mask is not None and hv_mask.sum() > 5:
        plot_adata = plot_adata[:, hv_mask].copy()
    sc.pp.pca(plot_adata)
    sc.pp.neighbors(plot_adata)
    sc.tl.umap(plot_adata)

    fig = sc.pl.umap(plot_adata, color=color, show=False, title=title)
    fig.figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig.figure)


def visualize_dataset(spec) -> dict:
    """Generate QC figures and summary tables for one processed dataset.

    Inputs:
        spec: Dataset specification.

    Outputs:
        dict: Visualization summary.
    """
    sample_manifest_path = TABLE_ROOT / f"{spec.dataset_id}_sample_manifest.csv"
    dataset_figure_dir = FIGURE_ROOT / spec.dataset_id
    dataset_figure_dir.mkdir(parents=True, exist_ok=True)

    if spec.dataset_id == "GSE200201":
        sample_manifest = pd.read_csv(TABLE_ROOT / f"{spec.dataset_id}_sample_manifest.csv")
        save_barplot(sample_manifest.set_index("sample_name")["cells"], f"{spec.dataset_id} sample cell counts", dataset_figure_dir / "sample_cells.png")
        save_histogram(sample_manifest, "cells", f"{spec.dataset_id} cells per sample", dataset_figure_dir / "cells_per_sample_hist.png")
        split_counts_path = MANIFEST_ROOT / f"{spec.dataset_id}_cell_split_counts.csv"
        if split_counts_path.exists() and split_counts_path.stat().st_size > 0:
            split_frame = pd.read_csv(split_counts_path)
            save_barplot(split_frame.set_index("split")["cells"], f"{spec.dataset_id} split composition", dataset_figure_dir / "split_composition.png")
        perturbation_path = MANIFEST_ROOT / f"{spec.dataset_id}_perturbation_counts.csv"
        if perturbation_path.exists() and perturbation_path.stat().st_size > 0:
            perturbation_frame = pd.read_csv(perturbation_path).sort_values("cells", ascending=False).head(20)
            save_barplot(
                perturbation_frame.set_index("perturbation_gene")["cells"],
                f"{spec.dataset_id} top perturbation groups",
                dataset_figure_dir / "top_perturbations.png",
            )
        summary_path = TABLE_ROOT / f"{spec.dataset_id}_summary.json"
        if summary_path.exists():
            summary_frame = pd.DataFrame([json.loads(summary_path.read_text(encoding="utf-8"))])
            if "gene_overlap_ratio_scgpt" in summary_frame.columns:
                plt.figure(figsize=(5, 4))
                sns.barplot(data=summary_frame, x="dataset_id", y="gene_overlap_ratio_scgpt")
                plt.ylim(0, 1)
                plt.title(f"{spec.dataset_id} scGPT gene overlap")
                plt.tight_layout()
                plt.savefig(dataset_figure_dir / "scgpt_gene_overlap.png", dpi=150)
                plt.close()

        summary = {
            "dataset_id": spec.dataset_id,
            "status": "completed_metadata_only",
            "figure_dir": str(dataset_figure_dir),
        }
        append_log("Tested&Ran", f"{spec.dataset_id}: generated metadata-driven perturb-seq readiness figures in {dataset_figure_dir}.")
        return summary

    if not spec.processed_path.exists():
        if sample_manifest_path.exists() and sample_manifest_path.stat().st_size > 0:
            sample_frame = pd.read_csv(sample_manifest_path)
            if "cells" in sample_frame.columns:
                save_barplot(sample_frame.set_index("sample_name")["cells"].head(20), f"{spec.dataset_id} sample cell counts", dataset_figure_dir / "sample_cells_top20.png")
            if "genes" in sample_frame.columns:
                save_histogram(sample_frame, "genes", f"{spec.dataset_id} genes per sample", dataset_figure_dir / "genes_per_sample_hist.png")

            split_manifest = MANIFEST_ROOT / f"{spec.dataset_id}_sample_split_manifest.csv"
            if split_manifest.exists() and split_manifest.stat().st_size > 0:
                split_frame = pd.read_csv(split_manifest)
                if "split" in split_frame.columns:
                    if "cells" in split_frame.columns:
                        split_counts = split_frame.groupby("split")["cells"].sum()
                    else:
                        split_counts = split_frame["split"].value_counts()
                    save_barplot(split_counts, f"{spec.dataset_id} split composition", dataset_figure_dir / "split_composition.png")

            summary = {
                "dataset_id": spec.dataset_id,
                "status": "completed_metadata_only",
                "figure_dir": str(dataset_figure_dir),
            }
            append_log("Tested&Ran", f"{spec.dataset_id}: generated metadata-only readiness figures in {dataset_figure_dir}.")
            return summary
        return {"dataset_id": spec.dataset_id, "status": "skipped_missing_processed"}

    adata = ad.read_h5ad(spec.processed_path)

    obs = adata.obs.copy()
    save_histogram(obs, "total_counts", f"{spec.dataset_id} total counts", dataset_figure_dir / "total_counts_hist.png")
    save_histogram(obs, "n_genes_by_counts", f"{spec.dataset_id} genes by counts", dataset_figure_dir / "n_genes_hist.png")

    if "split" in obs.columns:
        save_barplot(obs["split"].value_counts(), f"{spec.dataset_id} split composition", dataset_figure_dir / "split_composition.png")

    top_group_column = "perturbation_gene" if spec.split_strategy == "perturbation" else "patient_id"
    if top_group_column in obs.columns:
        top_counts = obs[top_group_column].astype(str).value_counts().head(20)
        save_barplot(top_counts, f"{spec.dataset_id} top {top_group_column}", dataset_figure_dir / f"{top_group_column}_top20.png")

    if "split" in obs.columns:
        save_embedding_plot(adata, "split", f"{spec.dataset_id} UMAP by split", dataset_figure_dir / "umap_by_split.png")
    if top_group_column in obs.columns:
        save_embedding_plot(adata, top_group_column, f"{spec.dataset_id} UMAP by {top_group_column}", dataset_figure_dir / f"umap_by_{top_group_column}.png")

    vocab_ratio = infer_gene_overlap_ratio(adata.var["gene_name"].astype(str), load_scgpt_vocab())
    overlap_frame = pd.DataFrame({"dataset_id": [spec.dataset_id], "gene_overlap_ratio_scgpt": [vocab_ratio]})
    overlap_frame.to_csv(TABLE_ROOT / f"{spec.dataset_id}_gene_overlap.csv", index=False)

    plt.figure(figsize=(5, 4))
    sns.barplot(data=overlap_frame, x="dataset_id", y="gene_overlap_ratio_scgpt")
    plt.ylim(0, 1)
    plt.title(f"{spec.dataset_id} scGPT gene overlap")
    plt.tight_layout()
    plt.savefig(dataset_figure_dir / "scgpt_gene_overlap.png", dpi=150)
    plt.close()

    summary = {
        "dataset_id": spec.dataset_id,
        "status": "completed",
        "figure_dir": str(dataset_figure_dir),
    }
    append_log("Tested&Ran", f"{spec.dataset_id}: generated QC and readiness figures in {dataset_figure_dir}.")
    return summary


def visualize_all() -> list[dict]:
    """Generate QC figures for all processed datasets.

    Outputs:
        list[dict]: Visualization summaries.
    """
    summaries = [visualize_dataset(spec) for spec in DATASET_SPECS]
    pd.DataFrame(summaries).to_csv(TABLE_ROOT / "visualization_summary.csv", index=False)
    return summaries


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Outputs:
        argparse.Namespace: Parsed CLI arguments.
    """
    parser = argparse.ArgumentParser(description="Generate Phase 2 QC figures.")
    return parser.parse_args()


def main() -> int:
    """Entry point for QC visualization.

    Outputs:
        int: Process exit code.
    """
    parse_args()
    visualize_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
