"""Unsupervised clustering for NavIC LOS / Multipath / NLOS label generation."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import Birch, KMeans, MiniBatchKMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLUSTERING_FEATURES,
    ID_TO_CLASS,
    LABELED_CSV,
    METRICS_DIR,
    RANDOM_STATE,
    ensure_dirs,
)

logger = logging.getLogger(__name__)


def _build_clusterer(name: str):
    if name == "KMeans":
        return KMeans(n_clusters=3, n_init=20, random_state=RANDOM_STATE)
    if name == "MiniBatchKMeans":
        return MiniBatchKMeans(
            n_clusters=3, n_init=10, batch_size=1024, random_state=RANDOM_STATE
        )
    if name == "GMM":
        return GaussianMixture(
            n_components=3, covariance_type="full", n_init=5, random_state=RANDOM_STATE
        )
    if name == "BIRCH":
        return Birch(n_clusters=3, threshold=0.6, branching_factor=50)
    raise ValueError(f"Unknown clustering algorithm: {name}")


def map_clusters_to_semantic_labels(
    df_sub: pd.DataFrame,
    raw_cluster_ids: np.ndarray,
) -> Tuple[np.ndarray, Dict[int, int], pd.DataFrame]:
    """Map arbitrary cluster IDs {0,1,2} to {0: LOS, 1: Multipath, 2: NLOS} using GNSS physics.

    LOS signals exhibit higher C/N0, higher Elevation, lower |CMC|, and lower CMC jitter.
    NLOS signals exhibit lower C/N0, lower Elevation, higher |CMC|, and higher CMC jitter.
    """
    tmp = pd.DataFrame(
        {
            "cluster": raw_cluster_ids,
            "cn0": df_sub["Cn0DbHz"].to_numpy(),
            "el": df_sub["ElevationDegrees"].to_numpy(),
            "abs_cmc": df_sub["abs_cmc_m"].to_numpy(),
            "cmc_std": df_sub["cmc_roll_std_5"].to_numpy(),
        }
    )
    stats = tmp.groupby("cluster").mean()

    # Standardize cluster means across the 3 clusters to form a unitless physical health score
    def _z(col: pd.Series) -> pd.Series:
        sd = col.std(ddof=0)
        return (col - col.mean()) / sd if sd > 1e-9 else col * 0.0

    health_score = (
        1.2 * _z(stats["cn0"])
        + 0.6 * _z(stats["el"])
        - 1.0 * _z(stats["abs_cmc"])
        - 0.8 * _z(stats["cmc_std"])
    )
    stats["health_score"] = health_score
    ordered_clusters = health_score.sort_values(ascending=False).index.tolist()

    # Highest health -> 0 (LOS), middle -> 1 (Multipath), lowest -> 2 (NLOS)
    cluster_to_label = {int(cid): sem_id for sem_id, cid in enumerate(ordered_clusters)}
    mapped = np.vectorize(cluster_to_label.get)(raw_cluster_ids)
    stats["semantic_id"] = [cluster_to_label[int(c)] for c in stats.index]
    stats["semantic_label"] = [ID_TO_CLASS[sid] for sid in stats["semantic_id"]]
    return mapped, cluster_to_label, stats.sort_values("semantic_id")


def _prepare_clustering_matrix(df: pd.DataFrame, cols: List[str]) -> np.ndarray:
    """Winsorize extreme tails [0.5%, 99.5%] and standardize before clustering."""
    X = df[cols].to_numpy(dtype=np.float64).copy()
    for j in range(X.shape[1]):
        lo, hi = np.nanpercentile(X[:, j], [0.5, 99.5])
        X[:, j] = np.clip(X[:, j], lo, hi)
    return StandardScaler().fit_transform(X)


def evaluate_clustering_suite(
    df_feat: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    algorithms: Tuple[str, ...] = ("KMeans", "GMM", "BIRCH", "MiniBatchKMeans"),
    per_prn: bool = True,
    min_prn_samples: int = 500,
    min_cluster_frac: float = 0.02,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Run all 4 clustering algorithms globally and per-PRN, compute metrics, and assign labels."""
    ensure_dirs()
    cols = feature_cols or CLUSTERING_FEATURES
    df = df_feat.copy().reset_index(drop=True)

    # Global clustering evaluation (winsorized + standardized so rare tails don't form singletons)
    X_global = _prepare_clustering_matrix(df, cols)

    metrics_rows: List[Dict] = []
    global_labels: Dict[str, np.ndarray] = {}
    global_stats: Dict[str, pd.DataFrame] = {}

    rng = np.random.RandomState(RANDOM_STATE)
    sil_sample = min(len(X_global), 15_000)

    for algo in algorithms:
        model = _build_clusterer(algo)
        if algo == "BIRCH" and len(X_global) > 35_000:
            sub_idx = rng.choice(len(X_global), size=35_000, replace=False)
            model.fit(X_global[sub_idx])
            raw_ids = model.predict(X_global)
        else:
            raw_ids = model.fit_predict(X_global)

        mapped_ids, _, stats = map_clusters_to_semantic_labels(df, raw_ids)
        global_labels[algo] = mapped_ids
        global_stats[algo] = stats

        counts = np.bincount(mapped_ids, minlength=3)
        min_frac = float(counts.min() / len(mapped_ids))
        is_balanced = min_frac >= min_cluster_frac

        sil = float(
            silhouette_score(
                X_global,
                mapped_ids,
                sample_size=sil_sample if len(X_global) > sil_sample else None,
                random_state=RANDOM_STATE,
            )
        )
        ch = float(calinski_harabasz_score(X_global, mapped_ids))
        db = float(davies_bouldin_score(X_global, mapped_ids))
        metrics_rows.append(
            {
                "scope": "Global",
                "Svid": 0,
                "algorithm": algo,
                "n_samples": len(df),
                "min_cluster_frac": min_frac,
                "is_balanced": is_balanced,
                "silhouette_score": sil,
                "calinski_harabasz": ch,
                "davies_bouldin": db,
            }
        )
        logger.info(
            "Global %-16s | Sil=%.4f CH=%.1f DB=%.4f min_frac=%.3f",
            algo,
            sil,
            ch,
            db,
            min_frac,
        )

    # Per-PRN clustering evaluation (mirrors ISRO paper Slide 10)
    per_prn_labels: Dict[str, np.ndarray] = {
        algo: np.full(len(df), -1, dtype=np.int64) for algo in algorithms
    }
    if per_prn:
        for svid, g in df.groupby("Svid"):
            if len(g) < min_prn_samples:
                continue
            idx = g.index.to_numpy()
            X_prn = _prepare_clustering_matrix(g, cols)
            sil_n = min(len(X_prn), 15_000)
            for algo in algorithms:
                model = _build_clusterer(algo)
                raw_ids = model.fit_predict(X_prn)
                mapped_ids, _, _ = map_clusters_to_semantic_labels(g, raw_ids)
                per_prn_labels[algo][idx] = mapped_ids
                counts = np.bincount(mapped_ids, minlength=3)
                min_frac = float(counts.min() / len(mapped_ids))
                sil = float(
                    silhouette_score(
                        X_prn,
                        mapped_ids,
                        sample_size=sil_n if len(X_prn) > sil_n else None,
                        random_state=RANDOM_STATE,
                    )
                )
                ch = float(calinski_harabasz_score(X_prn, mapped_ids))
                db = float(davies_bouldin_score(X_prn, mapped_ids))
                metrics_rows.append(
                    {
                        "scope": f"PRN_{svid}",
                        "Svid": int(svid),
                        "algorithm": algo,
                        "n_samples": len(g),
                        "min_cluster_frac": min_frac,
                        "is_balanced": min_frac >= min_cluster_frac,
                        "silhouette_score": sil,
                        "calinski_harabasz": ch,
                        "davies_bouldin": db,
                    }
                )

    df_metrics = pd.DataFrame(metrics_rows)

    # Choose best balanced clustering algorithm by Global Silhouette score
    global_metrics = df_metrics[df_metrics["scope"] == "Global"]
    balanced_global = global_metrics[global_metrics["is_balanced"]]
    pool = balanced_global if len(balanced_global) > 0 else global_metrics
    best_algo = str(pool.sort_values("silhouette_score", ascending=False).iloc[0]["algorithm"])

    for algo in algorithms:
        col_key = f"label_{algo.lower()}"
        df[col_key] = global_labels[algo]
        if per_prn:
            df[f"prn_label_{algo.lower()}"] = per_prn_labels[algo]

    df["label_id"] = global_labels[best_algo]
    df["label_name"] = df["label_id"].map(ID_TO_CLASS)
    df["labeling_algorithm"] = best_algo

    df_metrics.to_csv(METRICS_DIR / "clustering_metrics.csv", index=False)
    df.to_csv(LABELED_CSV, index=False, compression="gzip")
    logger.info(
        "Best global clustering algorithm: %s | Saved labeled dataset (%d rows) -> %s",
        best_algo,
        len(df),
        LABELED_CSV,
    )
    return df, df_metrics, {"best_algorithm": best_algo, "global_stats": global_stats}
