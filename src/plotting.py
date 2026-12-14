"""Visualization utilities for EDA, clustering, ML/DL benchmarks, and ENU positioning."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CLASS_NAMES, FIGURES_DIR, ensure_dirs

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def plot_eda_overview(df_feat: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> List[Path]:
    """Generate EDA figures: CMC vs C/N0, CMC vs Elevation, PRN distributions, and correlations."""
    ensure_dirs()
    saved: List[Path] = []

    # 1. Sampled scatter: abs_cmc_m vs Cn0DbHz & ElevationDegrees
    sample = df_feat.sample(n=min(15_000, len(df_feat)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sc1 = axes[0].scatter(
        sample["Cn0DbHz"],
        sample["abs_cmc_m"].clip(upper=10.0),
        c=sample["ElevationDegrees"],
        cmap="viridis",
        s=8,
        alpha=0.5,
    )
    axes[0].set_xlabel("C/N0 (dB-Hz)")
    axes[0].set_ylabel("|Detrended CMC| (m, clipped at 10 m)")
    axes[0].set_title("NavIC |CMC| vs C/N0 (colored by Elevation)")
    plt.colorbar(sc1, ax=axes[0], label="Elevation (deg)")

    sc2 = axes[1].scatter(
        sample["ElevationDegrees"],
        sample["abs_cmc_m"].clip(upper=10.0),
        c=sample["Cn0DbHz"],
        cmap="plasma",
        s=8,
        alpha=0.5,
    )
    axes[1].set_xlabel("Elevation Angle (deg)")
    axes[1].set_ylabel("|Detrended CMC| (m, clipped at 10 m)")
    axes[1].set_title("NavIC |CMC| vs Elevation Angle (colored by C/N0)")
    plt.colorbar(sc2, ax=axes[1], label="C/N0 (dB-Hz)")
    plt.tight_layout()
    p1 = out_dir / "eda_cmc_scatter.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. Per-PRN C/N0 and |CMC| boxplots + Inclination comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df_feat, x="Svid", y="Cn0DbHz", ax=axes[0], palette="Set2")
    axes[0].set_title("NavIC C/N0 Distribution by PRN (SVID)")
    axes[0].set_xlabel("NavIC PRN (SVID)")
    axes[0].set_ylabel("C/N0 (dB-Hz)")

    df_clip = df_feat.copy()
    df_clip["abs_cmc_clip"] = df_clip["abs_cmc_m"].clip(upper=6.0)
    sns.boxplot(data=df_clip, x="dataset_group", y="abs_cmc_clip", ax=axes[1], palette="Set1")
    axes[1].set_title("|CMC| Distribution: Flat vs Inclined Receiver")
    axes[1].set_xlabel("Dataset Group")
    axes[1].set_ylabel("|Detrended CMC| (m, clipped at 6 m)")
    plt.tight_layout()
    p2 = out_dir / "eda_prn_and_inclination.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2)

    # 3. Feature correlation heatmap
    corr_cols = [
        "abs_cmc_m",
        "cmc_roll_std_5",
        "abs_dd_cmc_mps",
        "Cn0DbHz",
        "ElevationDegrees",
        "cn0_el_resid",
        "abs_pr_prr_diff_mps",
        "pr_unc_m",
        "adr_unc_m",
        "UsedInFix",
    ]
    corr = df_feat[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("NavIC Multipath Feature Correlation Matrix")
    plt.tight_layout()
    p3 = out_dir / "eda_correlation_heatmap.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3)
    return saved


def plot_clustering_results(
    df_labeled: pd.DataFrame,
    df_metrics: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> List[Path]:
    """Plot cluster assignments (CMC vs C/N0 and Elevation) and Silhouette comparison."""
    ensure_dirs()
    saved: List[Path] = []
    palette = {"LOS": "#2c7bb6", "Multipath": "#fdae61", "NLOS": "#d7191c"}

    # 1. Clustered scatter plots (matching ISRO Slides 5, 8, 9)
    sample = df_labeled.sample(n=min(18_000, len(df_labeled)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(
        data=sample,
        x="Cn0DbHz",
        y=sample["abs_cmc_m"].clip(upper=8.0),
        hue="label_name",
        hue_order=CLASS_NAMES,
        palette=palette,
        s=10,
        alpha=0.55,
        ax=axes[0],
    )
    axes[0].set_title(f"Clustered NavIC Signals: |CMC| vs C/N0 ({df_labeled['labeling_algorithm'].iloc[0]})")
    axes[0].set_xlabel("C/N0 (dB-Hz)")
    axes[0].set_ylabel("|Detrended CMC| (m)")

    sns.scatterplot(
        data=sample,
        x="ElevationDegrees",
        y=sample["abs_cmc_m"].clip(upper=8.0),
        hue="label_name",
        hue_order=CLASS_NAMES,
        palette=palette,
        s=10,
        alpha=0.55,
        ax=axes[1],
    )
    axes[1].set_title("Clustered NavIC Signals: |CMC| vs Elevation Angle")
    axes[1].set_xlabel("Elevation Angle (deg)")
    axes[1].set_ylabel("|Detrended CMC| (m)")
    plt.tight_layout()
    p1 = out_dir / "clustering_los_mp_nlos.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. Silhouette Score comparison barplot across Global and major PRNs
    sub_m = df_metrics[df_metrics["scope"].isin(["Global", "PRN_2", "PRN_6", "PRN_9", "PRN_10"])]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=sub_m, x="scope", y="silhouette_score", hue="algorithm", ax=ax, palette="muted")
    ax.set_title("Unsupervised Clustering Silhouette Score by Scope & Algorithm")
    ax.set_xlabel("Evaluation Scope")
    ax.set_ylabel("Silhouette Score")
    plt.tight_layout()
    p2 = out_dir / "clustering_silhouette_comparison.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2)
    return saved


def plot_model_benchmarks(
    df_5fold: pd.DataFrame,
    df_grouped: pd.DataFrame,
    cm_ann: np.ndarray,
    out_dir: Path = FIGURES_DIR,
) -> List[Path]:
    """Plot 5-fold CV accuracy, Session-Grouped Full vs Receiver-Only CV, and Confusion Matrix."""
    ensure_dirs()
    saved: List[Path] = []

    # 1. Stratified 5-Fold CV Accuracy & Macro-F1
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    order = (
        df_5fold.groupby("model")["accuracy"].mean().sort_values(ascending=False).index.tolist()
    )
    sns.barplot(data=df_5fold, x="model", y="accuracy", order=order, ax=axes[0], palette="viridis")
    axes[0].set_ylim(0.5, 1.02)
    axes[0].set_title("Global 5-Fold Stratified CV Accuracy")
    axes[0].set_ylabel("Accuracy")

    # Session-Grouped CV comparison: Full vs Receiver-Only
    grp_plot = df_grouped[df_grouped["scope"].isin(["Global_Full", "Global_ReceiverOnly", "Global_Sequence"])]
    sns.barplot(data=grp_plot, x="model", y="accuracy", hue="scope", ax=axes[1], palette="Set2")
    axes[1].set_ylim(0.4, 1.02)
    axes[1].set_title("Leakage-Free Session-Grouped CV (Full vs Receiver-Only)")
    axes[1].set_ylabel("Accuracy")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    p1 = out_dir / "model_benchmark_comparison.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. Confusion matrix heatmap (normalized %)
    cm_norm = cm_ann.astype(np.float64) / np.maximum(cm_ann.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm * 100.0,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Clustered Ground Label")
    ax.set_title("PyTorch ANN 5-Fold OOF Confusion Matrix (%)")
    plt.tight_layout()
    p2 = out_dir / "ann_confusion_matrix.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2)
    return saved


def plot_positioning_validation(
    merged_fixes: pd.DataFrame,
    df_pos_summary: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> List[Path]:
    """Plot ENU scatter by multipath regime and horizontal positioning error CDF."""
    ensure_dirs()
    saved: List[Path] = []
    palette = {
        "LOS-Dominant": "#2c7bb6",
        "Multipath-Affected": "#fdae61",
        "NLOS-Contaminated": "#d7191c",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sample = merged_fixes.sample(n=min(12_000, len(merged_fixes)), random_state=42)
    sns.scatterplot(
        data=sample,
        x="east_m",
        y="north_m",
        hue="epoch_regime",
        palette=palette,
        s=12,
        alpha=0.55,
        ax=axes[0],
    )
    axes[0].axhline(0, color="k", lw=0.8, ls="--")
    axes[0].axvline(0, color="k", lw=0.8, ls="--")
    axes[0].set_title("Local ENU Positioning Scatter vs u-blox Reference")
    axes[0].set_xlabel("East Error (m)")
    axes[0].set_ylabel("North Error (m)")

    # CDF curves comparing All vs Quality-Gated vs NLOS-Contaminated
    for label, sub, col in [
        ("All Epochs", merged_fixes, "#444444"),
        (
            "Quality-Gated (LOS-Dominant, No NLOS)",
            merged_fixes[(merged_fixes["nlos_frac"] == 0.0) & (merged_fixes["los_frac"] >= 0.5)],
            "#2c7bb6",
        ),
        (
            "NLOS-Contaminated",
            merged_fixes[merged_fixes["epoch_regime"] == "NLOS-Contaminated"],
            "#d7191c",
        ),
    ]:
        if len(sub) == 0:
            continue
        errs = np.sort(sub["horiz_err_m"].to_numpy())
        cdf = np.arange(1, len(errs) + 1) / len(errs)
        axes[1].plot(errs, cdf, label=f"{label} (n={len(errs)})", color=col, lw=2)

    axes[1].set_xlim(0, np.percentile(merged_fixes["horiz_err_m"], 98))
    axes[1].set_xlabel("Horizontal 2D Positioning Error (m)")
    axes[1].set_ylabel("Empirical CDF")
    axes[1].set_title("Horizontal Error CDF: Unfiltered vs Multipath-Gated")
    axes[1].legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    p1 = out_dir / "positioning_enu_and_cdf.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)
    return saved
