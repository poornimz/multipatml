"""GNSS multipath feature engineering and PCA transformation."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import (
    ADR_STATE_CYCLE_SLIP,
    ADR_STATE_RESET,
    C_MPS,
    FEATURES_CSV,
    ensure_dirs,
)

logger = logging.getLogger(__name__)


def _robust_arc_detrend(t_sec: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Remove constant ambiguity N and slow linear iono/drift trend per continuous arc."""
    n = len(y)
    if n <= 3:
        return y - np.median(y)
    t0 = t_sec - t_sec[0]
    span = t0[-1] - t0[0]
    if span <= 0.0:
        return y - np.median(y)
    # Linear detrend for arcs >= 4 samples; two-pass IRLS for longer arcs so multipath bursts don't skew baseline
    slope, intercept = np.polyfit(t0, y, 1)
    resid = y - (slope * t0 + intercept)
    if n >= 8:
        mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
        if mad > 1e-6:
            inliers = np.abs(resid - np.median(resid)) <= max(3.0 * mad, 2.0)
            if inliers.sum() >= 5 and (t0[inliers][-1] - t0[inliers][0]) > 0.0:
                slope, intercept = np.polyfit(t0[inliers], y[inliers], 1)
                resid = y - (slope * t0 + intercept)
    # Center so median residual is 0 (representing LOS baseline)
    return resid - np.median(resid)


def engineer_features(
    df_raw: pd.DataFrame,
    require_elevation: bool = True,
    min_arc_len: int = 5,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """Compute NavIC multipath features from parsed GnssLogger Raw+Status observations.

    Key physics & chipset corrections:
      1. Exact int64 clock subtraction already performed in parser.py.
      2. Continuous carrier-lock arc segmentation on ADR valid/reset/cycle-slip flags,
         HardwareClockDiscontinuityCount changes, FullBiasNanos millisecond jumps, and time gaps.
      3. Epoch-wise common-mode clock drift removal across NavIC satellites to correct the
         MediaTek/OnePlus NavIC L5 ADR clock-drift scaling artifact, yielding sub-meter
         double-differenced CMC rate (dd_cmc_mps) and arc-detrended CMC (cmc_detrended_m).
    """
    ensure_dirs()
    df = df_raw.copy()

    # Keep valid pseudorange & carrier phase observations
    mask = df["valid_tow"].astype(bool) & df["valid_adr"].astype(bool)
    mask &= df["pseudorange_m"].notna() & df["AccumulatedDeltaRangeMeters"].notna()
    if require_elevation:
        mask &= df["ElevationDegrees"].notna() & (df["ElevationDegrees"] > 0.0)
    df = df.loc[mask].copy()

    # Sort deterministically by session, PRN, timestamp
    df = df.sort_values(["session_id", "Svid", "utcTimeMillis"]).reset_index(drop=True)

    # 1. Initial carrier-lock arc segmentation
    g_sat = df.groupby(["session_id", "Svid"], sort=False)
    dt_s = g_sat["utcTimeMillis"].diff().fillna(1000.0) / 1000.0
    dfb_abs = g_sat["FullBiasNanos"].diff().fillna(0).abs()
    hwc_chg = g_sat["HardwareClockDiscontinuityCount"].diff().fillna(0) != 0

    adr_state_int = df["AccumulatedDeltaRangeState"].astype(np.int64)
    adr_reset = (adr_state_int & ADR_STATE_RESET) != 0
    adr_slip = (adr_state_int & ADR_STATE_CYCLE_SLIP) != 0

    first_break = (
        adr_reset
        | adr_slip
        | hwc_chg
        | (dfb_abs > 1000)
        | (dt_s > 2.5)
        | (dt_s <= 0.0)
    )
    df["_arc_pre"] = first_break.groupby([df["session_id"], df["Svid"]], sort=False).cumsum()

    # 2. Epoch-differenced raw CMC rate & common-mode clock drift removal
    g_pre = df.groupby(["session_id", "Svid", "_arc_pre"], sort=False)
    d_pr = g_pre["pseudorange_m"].diff()
    d_adr = g_pre["AccumulatedDeltaRangeMeters"].diff()
    d_t = g_pre["utcTimeMillis"].diff() / 1000.0

    valid_diff = (d_t > 0.2) & (d_t <= 2.5)
    df["_d_cmc_raw_mps"] = np.where(valid_diff, (d_pr - d_adr) / d_t, np.nan)
    df["d_pr_mps"] = np.where(valid_diff, d_pr / d_t, np.nan)

    # Common-mode clock drift rate across NavIC satellites at each (session_id, utcTimeMillis)
    epoch_drift = df.groupby(["session_id", "utcTimeMillis"])["_d_cmc_raw_mps"].transform("median")
    df["_epoch_common_drift_mps"] = epoch_drift
    df["dd_cmc_mps"] = df["_d_cmc_raw_mps"] - df["_epoch_common_drift_mps"]

    # Detect unflagged cycle slips / code outliers (|dd_cmc_mps| > 30 m/s) and split arcs there
    unflagged_jump = df["dd_cmc_mps"].abs() > 30.0
    final_break = first_break | unflagged_jump
    df["arc_id"] = final_break.groupby([df["session_id"], df["Svid"]], sort=False).cumsum()

    # Recompute d_pr_mps and dd_cmc_mps cleanly on final arcs
    g_arc = df.groupby(["session_id", "Svid", "arc_id"], sort=False)
    d_pr = g_arc["pseudorange_m"].diff()
    d_adr = g_arc["AccumulatedDeltaRangeMeters"].diff()
    d_t = g_arc["utcTimeMillis"].diff() / 1000.0
    valid_diff = (d_t > 0.2) & (d_t <= 2.5)
    df["_d_cmc_raw_mps"] = np.where(valid_diff, (d_pr - d_adr) / d_t, np.nan)
    df["d_pr_mps"] = np.where(valid_diff, d_pr / d_t, np.nan)
    df["_epoch_common_drift_mps"] = df.groupby(["session_id", "utcTimeMillis"])["_d_cmc_raw_mps"].transform("median")
    df["dd_cmc_mps"] = (df["_d_cmc_raw_mps"] - df["_epoch_common_drift_mps"]).fillna(0.0)
    df["abs_dd_cmc_mps"] = df["dd_cmc_mps"].abs()

    # 3. Integrate session common-mode drift to remove nonlinear TCXO clock-drift from raw CMC
    epoch_table = (
        df[["session_id", "utcTimeMillis", "_epoch_common_drift_mps"]]
        .drop_duplicates(subset=["session_id", "utcTimeMillis"])
        .sort_values(["session_id", "utcTimeMillis"])
        .copy()
    )
    epoch_table["_dt_s"] = (
        epoch_table.groupby("session_id")["utcTimeMillis"].diff().fillna(0.0) / 1000.0
    ).clip(lower=0.0, upper=5.0)
    epoch_table["_drift_med_fill"] = (
        epoch_table.groupby("session_id")["_epoch_common_drift_mps"]
        .transform(lambda s: s.ffill().bfill().fillna(0.0))
    )
    epoch_table["_session_cum_drift_m"] = (
        (epoch_table["_drift_med_fill"] * epoch_table["_dt_s"])
        .groupby(epoch_table["session_id"])
        .cumsum()
    )
    df = df.merge(
        epoch_table[["session_id", "utcTimeMillis", "_session_cum_drift_m"]],
        on=["session_id", "utcTimeMillis"],
        how="left",
    )

    df["raw_cmc_m"] = df["pseudorange_m"] - df["AccumulatedDeltaRangeMeters"]
    df["cmc_clock_free_m"] = df["raw_cmc_m"] - df["_session_cum_drift_m"].fillna(0.0)

    # Filter short arcs (< min_arc_len) where baseline ambiguity cannot be estimated reliably
    arc_lengths = df.groupby(["session_id", "Svid", "arc_id"])["utcTimeMillis"].transform("size")
    df["arc_length"] = arc_lengths
    df = df.loc[df["arc_length"] >= min_arc_len].copy().reset_index(drop=True)

    # Arc-wise robust detrending to remove ambiguity N and slow 2*I drift
    cmc_detrended = np.empty(len(df), dtype=np.float64)
    for _, idx in df.groupby(["session_id", "Svid", "arc_id"], sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=np.int64)
        t_sec = df["utcTimeMillis"].to_numpy()[pos] / 1000.0
        y = df["cmc_clock_free_m"].to_numpy()[pos]
        cmc_detrended[pos] = _robust_arc_detrend(t_sec, y)

    df["cmc_detrended_m"] = cmc_detrended
    df["abs_cmc_m"] = np.abs(cmc_detrended)

    # Filter extreme unflagged cycle-slip glitches (>100 m) before computing rolling features
    df = df.loc[df["abs_cmc_m"] <= 100.0].copy().reset_index(drop=True)

    # 4. Rolling temporal CMC & C/N0 features within each continuous arc
    g_arc = df.groupby(["session_id", "Svid", "arc_id"], sort=False)
    df["cmc_roll_std_5"] = g_arc["cmc_detrended_m"].transform(lambda s: s.rolling(5, min_periods=2, center=True).std()).fillna(0.0)
    df["cmc_roll_std_15"] = g_arc["cmc_detrended_m"].transform(lambda s: s.rolling(15, min_periods=3, center=True).std()).fillna(0.0)
    df["cmc_abs_roll_mean_5"] = g_arc["abs_cmc_m"].transform(lambda s: s.rolling(5, min_periods=1, center=True).mean()).fillna(0.0)

    df["cn0_roll_mean_5"] = g_arc["Cn0DbHz"].transform(lambda s: s.rolling(5, min_periods=1, center=True).mean())
    df["cn0_roll_std_5"] = g_arc["Cn0DbHz"].transform(lambda s: s.rolling(5, min_periods=2, center=True).std()).fillna(0.0)
    df["cn0_diff_1"] = g_arc["Cn0DbHz"].diff().fillna(0.0)

    # 5. Signal quality, elevation, and uncertainty observables
    df["BasebandCn0DbHz"] = df["BasebandCn0DbHz"].fillna(df["Cn0DbHz"])
    df["cn0_baseband_diff"] = df["Cn0DbHz"] - df["BasebandCn0DbHz"]
    df["SnrInDb"] = df["SnrInDb"].fillna(df["Cn0DbHz"] - 18.0)
    df["snr_cn0_diff"] = df["SnrInDb"] - df["Cn0DbHz"]
    df["sin_elevation"] = np.sin(np.deg2rad(df["ElevationDegrees"].clip(0.0, 90.0)))

    # Expected C/N0 vs elevation residual (binned smooth curve across dataset)
    el_bin = (df["ElevationDegrees"] / 5.0).round() * 5.0
    expected_cn0 = df.groupby(el_bin)["Cn0DbHz"].transform("median")
    df["cn0_el_resid"] = df["Cn0DbHz"] - expected_cn0

    # Pseudorange-rate (Doppler) consistency residual
    df["pr_prr_diff_mps"] = (df["d_pr_mps"] - df["PseudorangeRateMetersPerSecond"]).fillna(0.0)
    df["abs_pr_prr_diff_mps"] = df["pr_prr_diff_mps"].abs()

    df["pr_unc_m"] = df["ReceivedSvTimeUncertaintyNanos"].fillna(50.0) * 1e-9 * C_MPS
    df["adr_unc_m"] = df["AccumulatedDeltaRangeUncertaintyMeters"].fillna(0.005)
    df["PseudorangeRateUncertaintyMetersPerSecond"] = df["PseudorangeRateUncertaintyMetersPerSecond"].fillna(0.15)
    df["AgcDb"] = df["AgcDb"].fillna(df["AgcDb"].median())
    df["AzimuthDegrees"] = df["AzimuthDegrees"].fillna(0.0)

    # Drop temporary internal helper columns
    drop_cols = [c for c in df.columns if c.startswith("_")]
    df = df.drop(columns=drop_cols)

    out = FEATURES_CSV if save_path is None else save_path
    df.to_csv(out, index=False, compression="gzip")
    logger.info("Engineered %d feature rows (%d cols) -> %s", len(df), df.shape[1], out)
    return df


def fit_transform_pca(
    X_train: np.ndarray,
    X_eval: Optional[np.ndarray] = None,
    n_components: int = 3,
) -> Tuple[np.ndarray, Optional[np.ndarray], StandardScaler, PCA]:
    """Fit StandardScaler + PCA on training features only and transform train/eval splits."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    pca = PCA(n_components=min(n_components, X_tr_s.shape[1]), random_state=42)
    Z_tr = pca.fit_transform(X_tr_s)
    Z_ev = pca.transform(scaler.transform(X_eval)) if X_eval is not None else None
    return Z_tr, Z_ev, scaler, pca
