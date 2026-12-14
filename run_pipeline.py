"""End-to-end CLI entrypoint for the NavIC Multipath ML/DL workflow."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.clustering import evaluate_clustering_suite
from src.config import FEATURES_CSV, LABELED_CSV, METRICS_DIR, ensure_dirs
from src.features import engineer_features
from src.parser import load_parsed_navic, parse_all_logs
from src.plotting import (
    plot_clustering_results,
    plot_eda_overview,
    plot_model_benchmarks,
    plot_positioning_validation,
)
from src.positioning import validate_positioning_impact
from src.train import train_and_save_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("navic_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="NavIC Multipath Classification End-to-End ML/DL Pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "parse", "features", "cluster", "train", "position"],
        default="all",
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument("--force-parse", action="store_true", help="Re-parse raw .txt GNSS logs even if cached")
    args = parser.parse_args()

    ensure_dirs()
    stage = args.stage

    if stage in ("all", "parse"):
        logger.info("=== Stage 1: Parsing Raw GnssLogger Logs ===")
        df_raw, _, _ = parse_all_logs(force=args.force_parse)
    elif stage == "features":
        df_raw = load_parsed_navic()

    if stage in ("all", "features"):
        logger.info("=== Stage 2: Feature Engineering & EDA ===")
        df_feat = engineer_features(df_raw, require_elevation=True, min_arc_len=4)
        plot_eda_overview(df_feat)
    elif stage == "cluster":
        df_feat = pd.read_csv(FEATURES_CSV, compression="gzip")

    if stage in ("all", "cluster"):
        logger.info("=== Stage 3: Unsupervised Clustering & Label Generation ===")
        df_labeled, df_clust_metrics, _ = evaluate_clustering_suite(df_feat)
        plot_clustering_results(df_labeled, df_clust_metrics)
    elif stage == "train":
        df_labeled = pd.read_csv(LABELED_CSV, compression="gzip")

    if stage in ("all", "train"):
        logger.info("=== Stage 4: Supervised ML & PyTorch Deep Learning ===")
        train_out = train_and_save_all(df_labeled)
        import numpy as np
        cm_ann = np.array(train_out["report"]["confusion_matrix_ann_5fold"])
        plot_model_benchmarks(train_out["df_5fold"], train_out["df_grouped"], cm_ann)
        df_with_preds = train_out["df_with_preds"]
    elif stage == "position":
        df_with_preds = pd.read_csv(METRICS_DIR / "navic_with_oof_predictions.csv.gz", compression="gzip")

    if stage in ("all", "position"):
        logger.info("=== Stage 5: Positioning Validation ===")
        merged_fixes, df_pos_summary, _ = validate_positioning_impact(df_with_preds)
        plot_positioning_validation(merged_fixes, df_pos_summary)

    logger.info("Pipeline stage '%s' completed successfully.", stage)


if __name__ == "__main__":
    main()
