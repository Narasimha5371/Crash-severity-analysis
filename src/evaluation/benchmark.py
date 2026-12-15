import os
import yaml
import logging
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from ..models.factory import build_model
from ..data.dataset import get_dataloaders
from .metrics import evaluate_model_performance

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def run_comparative_benchmark(
    checkpoint_dir: str = "checkpoints",
    image_dir: str = "data/processed/images",
    output_dir: str = "reports",
    config_path: str = "configs/config.yaml"
) -> pd.DataFrame:
    """
    Evaluates all four trained vision models on the test set,
    plots confusion matrices, merges with carbon data, and produces a benchmark summary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    os.makedirs(output_dir, exist_ok=True)
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    _, _, test_loader, _ = get_dataloaders(image_dir=image_dir, config_path=config_path)
    class_names = config["data"]["target_names"]

    model_families = ["cnn", "vit", "swin", "maxvit"]
    results = []
    cms = {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for family in model_families:
        ckpt_path = os.path.join(checkpoint_dir, f"{family}_best.pt")
        if not os.path.exists(ckpt_path):
            logger.warning(f"Checkpoint for {family} not found at {ckpt_path}. Skipping.")
            continue

        logger.info(f"Evaluating {family.upper()} on test set...")
        model = build_model(family, num_classes=3, pretrained=False)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

        metrics = evaluate_model_performance(model, test_loader, device=device)
        metrics["model_name"] = family
        cms[family] = np.array(metrics["confusion_matrix"])

        # History info
        history = ckpt.get("history", {})
        metrics["stopped_epoch"] = history.get("stopped_epoch", 50)
        metrics["total_time_seconds"] = round(history.get("total_time_seconds", 0.0), 1)

        results.append(metrics)

    if not results:
        logger.error("No models were evaluated. Please train the models first.")
        return pd.DataFrame()

    df_perf = pd.DataFrame(results)

    # Plot 2x2 grid of confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, family in enumerate(model_families):
        ax = axes[idx]
        if family in cms:
            cm = cms[family]
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
                ax=ax,
                cbar=False
            )
            ax.set_title(f"{family.upper()} Confusion Matrix", fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted Class", fontsize=9)
            ax.set_ylabel("True Class", fontsize=9)
        else:
            ax.text(0.5, 0.5, f"{family.upper()} Not Evaluated", ha="center", va="center")
            ax.axis("off")

    plt.suptitle("NHTSA Crash Severity 3-Class Confusion Matrices", fontsize=13, fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(figures_dir, "confusion_matrices.png")
    plt.savefig(cm_path, dpi=200)
    plt.close(fig)

    # Merge with carbon emissions if available
    carbon_csv = os.path.join("carbon_reports", "emissions_summary.csv")
    if os.path.exists(carbon_csv):
        df_carbon = pd.read_csv(carbon_csv)
        df_merged = df_perf.merge(df_carbon, on="model_name", how="left")
        df_merged["co2_grams"] = (df_merged["emissions_kg_co2"] * 1000).round(2)
        df_merged["carbon_efficiency"] = (
            df_merged["macro_f1"] / (df_merged["emissions_kg_co2"] + 1e-7)
        ).round(2)
    else:
        df_merged = df_perf

    # Format percentages
    display_df = df_merged.copy()
    display_df["accuracy"] = (display_df["accuracy"] * 100).round(2).astype(str) + "%"
    display_df["macro_f1"] = (display_df["macro_f1"] * 100).round(2).astype(str) + "%"
    display_df["weighted_f1"] = (display_df["weighted_f1"] * 100).round(2).astype(str) + "%"
    display_df["precision"] = (display_df["precision"] * 100).round(2).astype(str) + "%"
    display_df["recall"] = (display_df["recall"] * 100).round(2).astype(str) + "%"

    # Save benchmark markdown
    md_path = os.path.join(output_dir, "benchmark_summary.md")
    report = []
    report.append("# Comparative Vision Architecture Benchmark: Crash Severity Analysis\n")
    report.append("## Overview")
    report.append(
        "Performance and carbon efficiency comparison across four vision architectures "
        "trained on multimodal crash representations derived from NHTSA records and crash media:\n"
    )
    cols_to_show = [
        col for col in [
            "model_name", "accuracy", "macro_f1", "weighted_f1", "precision", "recall",
            "stopped_epoch", "total_time_seconds", "total_energy_kwh", "co2_grams", "carbon_efficiency"
        ] if col in display_df.columns
    ]
    report.append(display_df[cols_to_show].to_markdown(index=False))
    report.append("\n\n## Confusion Matrices")
    report.append("![Confusion Matrices](figures/confusion_matrices.png)\n")

    with open(md_path, "w") as f:
        f.write("\n".join(report))

    csv_path = os.path.join(output_dir, "benchmark_metrics.csv")
    df_merged.to_csv(csv_path, index=False)
    logger.info(f"Saved benchmark summary report to {md_path} and CSV to {csv_path}")
    return df_merged

if __name__ == "__main__":
    run_comparative_benchmark()
