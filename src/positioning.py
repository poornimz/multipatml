"""Positioning validation module: ENU error analysis vs NavIC multipath classification."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import FIXES_CSV, METRICS_DIR, ensure_dirs
from src.parser import parse_ground_truth_positions

logger = logging.getLogger(__name__)

# WGS84 ellipsoid constants
_WGS84_A = 6_378_137.0
_WGS84_E2 = 6.69437999014e-3


def geodetic_to_enu(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_m: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
    alt0_m: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert geodetic (lat, lon, alt) arrays to local East-North-Up (meters) around reference."""
    lat0 = np.deg2rad(lat0_deg)
    sin_lat0 = np.sin(lat0)
    cos_lat0 = np.cos(lat0)

    denom = np.sqrt(1.0 - _WGS84_E2 * sin_lat0 ** 2)
    r_n = _WGS84_A / denom
    r_m = _WGS84_A * (1.0 - _WGS84_E2) / (denom ** 3)

    d_lat = np.deg2rad(lat_deg - lat0_deg)
    d_lon = np.deg2rad(lon_deg - lon0_deg)

    east = (r_n + alt0_m) * cos_lat0 * d_lon
    north = (r_m + alt0_m) * d_lat
    up = alt_m - alt0_m
    return east, north, up


def _compute_error_stats(horiz_err: np.ndarray, reported_acc: np.ndarray) -> Dict[str, float]:
    if len(horiz_err) == 0:
        return {
            "n_epochs": 0,
            "horiz_rmse_m": np.nan,
            "horiz_mae_m": np.nan,
            "cep50_m": np.nan,
            "cep95_m": np.nan,
            "mean_reported_acc_m": np.nan,
        }
    return {
        "n_epochs": int(len(horiz_err)),
        "horiz_rmse_m": float(np.sqrt(np.mean(horiz_err ** 2))),
        "horiz_mae_m": float(np.mean(horiz_err)),
        "cep50_m": float(np.percentile(horiz_err, 50)),
        "cep95_m": float(np.percentile(horiz_err, 95)),
        "mean_reported_acc_m": float(np.nanmean(reported_acc)),
    }


def validate_positioning_impact(
    df_preds: Optional[pd.DataFrame] = None,
    pred_col: str = "oof_pred_ann_full",
    provider: str = "GPS",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Quantify positioning accuracy improvement when gating/weighting by NavIC predictions."""
    ensure_dirs()
    if df_preds is None:
        df_preds = pd.read_csv(METRICS_DIR / "navic_with_oof_predictions.csv.gz", compression="gzip")

    df_fix = pd.read_csv(FIXES_CSV, compression="gzip")
    df_fix = df_fix[df_fix["Provider"] == provider].copy()
    df_fix["utc_sec_ms"] = (df_fix["UnixTimeMillis"] // 1000) * 1000

    gt_df = parse_ground_truth_positions()
    gt_ground = gt_df[gt_df["setup_type"] == "ground_surface"].iloc[0]
    gt_stand = gt_df[gt_df["setup_type"] == "stand_22cm"].iloc[0]

    # Attach appropriate u-blox ground truth (stand_22cm for inclination runs, ground_surface for flat runs)
    is_inc = df_fix["has_inclination"].astype(bool).to_numpy()
    lat0 = np.where(is_inc, gt_stand["latitude_deg"], gt_ground["latitude_deg"])
    lon0 = np.where(is_inc, gt_stand["longitude_deg"], gt_ground["longitude_deg"])
    alt0 = np.where(is_inc, gt_stand["altitude_msl_m"], gt_ground["altitude_msl_m"])

    # Compute local ENU relative to each setup's ground truth
    east = np.empty(len(df_fix), dtype=np.float64)
    north = np.empty(len(df_fix), dtype=np.float64)
    up = np.empty(len(df_fix), dtype=np.float64)
    for inc_flag, gt_row in [(False, gt_ground), (True, gt_stand)]:
        m = is_inc == inc_flag
        if m.any():
            e, n, u = geodetic_to_enu(
                df_fix.loc[m, "LatitudeDegrees"].to_numpy(),
                df_fix.loc[m, "LongitudeDegrees"].to_numpy(),
                df_fix.loc[m, "AltitudeMeters"].to_numpy(),
                float(gt_row["latitude_deg"]),
                float(gt_row["longitude_deg"]),
                float(gt_row["altitude_msl_m"]),
            )
            east[m], north[m], up[m] = e, n, u

    df_fix["east_m"] = east
    df_fix["north_m"] = north
    df_fix["up_m"] = up
    df_fix["horiz_err_m"] = np.sqrt(east ** 2 + north ** 2)

    # Aggregate NavIC satellite predictions per (session_id, utc_sec_ms)
    df_p = df_preds.copy()
    df_p["utc_sec_ms"] = (df_p["utcTimeMillis"] // 1000) * 1000
    df_p["is_los"] = (df_p[pred_col] == 0).astype(float)
    df_p["is_mp"] = (df_p[pred_col] == 1).astype(float)
    df_p["is_nlos"] = (df_p[pred_col] == 2).astype(float)

    epoch_agg = (
        df_p.groupby(["session_id", "utc_sec_ms"], as_index=False)
        .agg(
            n_navic_sats=("Svid", "nunique"),
            los_frac=("is_los", "mean"),
            mp_frac=("is_mp", "mean"),
            nlos_frac=("is_nlos", "mean"),
            mean_abs_cmc_m=("abs_cmc_m", "mean"),
            mean_cn0_dbhz=("Cn0DbHz", "mean"),
            mean_el_deg=("ElevationDegrees", "mean"),
        )
    )

    merged = df_fix.merge(epoch_agg, on=["session_id", "utc_sec_ms"], how="inner")
    merged["epoch_regime"] = np.where(
        merged["nlos_frac"] > 0.0,
        "NLOS-Contaminated",
        np.where(merged["los_frac"] >= 0.5, "LOS-Dominant", "Multipath-Affected"),
    )

    # Summary table by regime & quality gating
    summary_rows = []
    subsets = [
        ("All Epochs (Unfiltered)", merged),
        ("LOS-Dominant Epochs", merged[merged["epoch_regime"] == "LOS-Dominant"]),
        ("Multipath-Affected Epochs", merged[merged["epoch_regime"] == "Multipath-Affected"]),
        ("NLOS-Contaminated Epochs", merged[merged["epoch_regime"] == "NLOS-Contaminated"]),
        ("Quality-Gated (No NLOS & LOS>=50%)", merged[(merged["nlos_frac"] == 0.0) & (merged["los_frac"] >= 0.5)]),
        ("Flat (No Inclination)", merged[~merged["has_inclination"].astype(bool)]),
        ("Inclined (0-180 deg)", merged[merged["has_inclination"].astype(bool)]),
    ]
    for label, sub in subsets:
        stats = _compute_error_stats(sub["horiz_err_m"].to_numpy(), sub["AccuracyMeters"].to_numpy())
        summary_rows.append({"subset": label, **stats})

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(METRICS_DIR / "positioning_validation_summary.csv", index=False)

    # Per-session & inclination breakdown
    sess_rows = []
    for (sess, grp, inc), g in merged.groupby(["session_id", "dataset_group", "inclination_deg"], dropna=False):
        stats_all = _compute_error_stats(g["horiz_err_m"].to_numpy(), g["AccuracyMeters"].to_numpy())
        gated = g[(g["nlos_frac"] == 0.0) & (g["los_frac"] >= 0.5)]
        stats_gated = _compute_error_stats(gated["horiz_err_m"].to_numpy(), gated["AccuracyMeters"].to_numpy())
        sess_rows.append(
            {
                "session_id": sess,
                "dataset_group": grp,
                "inclination_deg": inc,
                "los_frac_mean": float(g["los_frac"].mean()),
                "mp_frac_mean": float(g["mp_frac"].mean()),
                "nlos_frac_mean": float(g["nlos_frac"].mean()),
                "all_rmse_m": stats_all["horiz_rmse_m"],
                "all_cep95_m": stats_all["cep95_m"],
                "gated_epochs": stats_gated["n_epochs"],
                "gated_rmse_m": stats_gated["horiz_rmse_m"],
                "gated_cep95_m": stats_gated["cep95_m"],
            }
        )
    df_sess = pd.DataFrame(sess_rows)
    df_sess.to_csv(METRICS_DIR / "positioning_by_session.csv", index=False)
    logger.info("Saved positioning validation summary -> %s", METRICS_DIR)
    return merged, df_summary, df_sess
