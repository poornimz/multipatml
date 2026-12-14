"""Streaming parser for Android GnssLogger logs and u-blox ground truth files."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    ADR_STATE_VALID,
    C_MPS,
    FIXES_CSV,
    GROUND_TRUTH_FILE,
    NAVIC_CONSTELLATION_TYPE,
    RAW_DATA_DIR,
    RAW_NAVIC_CSV,
    SESSION_SUMMARY_CSV,
    STATE_CODE_LOCK,
    STATE_TOW_DECODED,
    STATE_TOW_KNOWN,
    WEEK_NANOS,
    ensure_dirs,
)

logger = logging.getLogger(__name__)


def _safe_float(val: str, default: float = np.nan) -> float:
    if val == "" or val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _safe_int(val: str, default: int = 0) -> int:
    if val == "" or val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def compute_pseudorange_m(
    time_nanos: int,
    full_bias_nanos: int,
    received_sv_time_nanos: int,
    time_offset_nanos: float = 0.0,
    bias_nanos: float = 0.0,
) -> float:
    """Compute GNSS pseudorange in meters using exact integer nanosecond subtraction.

    Using Python arbitrary-precision int before converting to float prevents IEEE-754
    float64 mantissa truncation (~256 ns / ~77 m) on 19-digit FullBiasNanos values.
    """
    t_rx_gnss_ns = (time_nanos - full_bias_nanos) % WEEK_NANOS
    dt_ns = (t_rx_gnss_ns - received_sv_time_nanos) + (time_offset_nanos - bias_nanos)
    half_week = WEEK_NANOS / 2.0
    if dt_ns > half_week:
        dt_ns -= WEEK_NANOS
    elif dt_ns < -half_week:
        dt_ns += WEEK_NANOS
    return float(dt_ns) * 1e-9 * C_MPS


def parse_ground_truth_positions(path: Path = GROUND_TRUTH_FILE) -> pd.DataFrame:
    """Parse u-blox ground truth positions and flag/correct known longitude typo.

    The raw ground truth file lists latitude ~18.56334 (Pune, India) with longitude
    '78.83323500', whereas all GNSS logs in this dataset sit at ~73.83318 E.
    Both raw and corrected longitudes (73.833...) are returned for transparency.
    """
    if not path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {path}")

    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    records = []
    for idx, block in enumerate(blocks):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        desc = lines[0] if lines else f"site_{idx}"
        lon = lat = alt = np.nan
        for ln in lines[1:]:
            low = ln.lower()
            if low.startswith("longitude:"):
                lon = float(ln.split(":", 1)[1].strip())
            elif low.startswith("latitude:"):
                lat = float(ln.split(":", 1)[1].strip())
            elif low.startswith("altitude"):
                val_str = ln.split(":", 1)[1].strip().rstrip("mM ")
                alt = float(val_str)

        # Auto-correct 78.833... -> 73.833... single-digit typo when latitude is ~18.56 N
        lon_corrected = lon - 5.0 if (18.0 <= lat <= 19.0 and 78.0 <= lon <= 79.0) else lon
        setup_type = "stand_22cm" if "stand" in desc.lower() else "ground_surface"
        records.append(
            {
                "setup_type": setup_type,
                "description": desc,
                "latitude_deg": lat,
                "longitude_raw_deg": lon,
                "longitude_deg": lon_corrected,
                "altitude_msl_m": alt,
            }
        )
    return pd.DataFrame(records)


def discover_gnss_logs(raw_data_dir: Path = RAW_DATA_DIR) -> List[Dict]:
    """Discover all raw GnssLogger .txt files and extract session metadata."""
    if not raw_data_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_data_dir}")

    log_infos: List[Dict] = []
    for txt_path in sorted(raw_data_dir.rglob("gnss_log_*.txt")):
        if txt_path.name.endswith("_rnx_data.txt"):
            continue
        rel_parts = txt_path.relative_to(raw_data_dir).parts
        folder_group = rel_parts[0] if len(rel_parts) >= 2 else "unknown"
        sub_label = rel_parts[1] if len(rel_parts) >= 3 else txt_path.stem

        if "no inclination" in folder_group.lower():
            dataset_group = "no_inclination"
            inclination_deg = 0.0
            has_inclination = False
            session_id = f"flat_{sub_label}"
        elif "inclination" in folder_group.lower():
            dataset_group = "with_inclination"
            inclination_deg = _safe_float(sub_label, np.nan)
            has_inclination = True
            session_id = f"inc_{sub_label}"
        else:
            dataset_group = folder_group
            inclination_deg = np.nan
            has_inclination = False
            session_id = sub_label

        log_infos.append(
            {
                "session_id": session_id,
                "dataset_group": dataset_group,
                "has_inclination": has_inclination,
                "inclination_deg": inclination_deg,
                "sub_label": sub_label,
                "txt_path": txt_path,
                "file_size_mb": round(txt_path.stat().st_size / (1024 * 1024), 2),
            }
        )
    return log_infos


def parse_single_gnss_log(
    log_info: Dict,
    constellation_type: int = NAVIC_CONSTELLATION_TYPE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stream-parse one GnssLogger .txt file for target constellation Raw + Status + Fix + Orientation."""
    txt_path: Path = log_info["txt_path"]
    session_id: str = log_info["session_id"]

    raw_cols: Optional[List[str]] = None
    fix_cols: Optional[List[str]] = None
    orient_cols: Optional[List[str]] = None

    raw_idx: Dict[str, int] = {}
    fix_idx: Dict[str, int] = {}

    current_status: Dict[Tuple[int, float], Tuple[float, float, int, int, int, float]] = {}
    latest_orient = (np.nan, np.nan, np.nan)  # yaw, roll, pitch

    navic_rows: List[Dict] = []
    fix_rows: List[Dict] = []

    target_ct_str = str(constellation_type)

    with txt_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("# "):
                header = line[2:].strip().split(",")
                tag = header[0]
                if tag == "Raw":
                    raw_cols = header
                    raw_idx = {c: i for i, c in enumerate(raw_cols)}
                elif tag == "Fix":
                    fix_cols = header
                    fix_idx = {c: i for i, c in enumerate(fix_cols)}
                elif tag == "OrientationDeg":
                    orient_cols = header
                continue

            if line.startswith("Status,"):
                parts = line.rstrip("\r\n").split(",")
                if len(parts) < 14:
                    continue
                if parts[3] == "0":
                    current_status = {}
                if parts[4] == target_ct_str:
                    svid = _safe_int(parts[5], -1)
                    freq = _safe_float(parts[6], 0.0)
                    az = _safe_float(parts[8], np.nan)
                    el = _safe_float(parts[9], np.nan)
                    used = _safe_int(parts[10], 0)
                    has_alm = _safe_int(parts[11], 0)
                    has_eph = _safe_int(parts[12], 0)
                    st_cn0 = _safe_float(parts[7], np.nan)
                    current_status[(svid, freq)] = (az, el, used, has_alm, has_eph, st_cn0)

            elif line.startswith("OrientationDeg,") and orient_cols:
                parts = line.rstrip("\r\n").split(",")
                if len(parts) >= 6:
                    latest_orient = (
                        _safe_float(parts[3]),
                        _safe_float(parts[4]),
                        _safe_float(parts[5]),
                    )

            elif line.startswith("Fix,") and fix_cols:
                parts = line.rstrip("\r\n").split(",")
                provider = parts[fix_idx["Provider"]]
                if provider in ("GPS", "FLP"):
                    fix_rows.append(
                        {
                            "session_id": session_id,
                            "dataset_group": log_info["dataset_group"],
                            "has_inclination": log_info["has_inclination"],
                            "inclination_deg": log_info["inclination_deg"],
                            "Provider": provider,
                            "LatitudeDegrees": _safe_float(parts[fix_idx["LatitudeDegrees"]]),
                            "LongitudeDegrees": _safe_float(parts[fix_idx["LongitudeDegrees"]]),
                            "AltitudeMeters": _safe_float(parts[fix_idx["AltitudeMeters"]]),
                            "SpeedMps": _safe_float(parts[fix_idx["SpeedMps"]]),
                            "AccuracyMeters": _safe_float(parts[fix_idx["AccuracyMeters"]]),
                            "BearingDegrees": _safe_float(parts[fix_idx["BearingDegrees"]]),
                            "UnixTimeMillis": _safe_int(parts[fix_idx["UnixTimeMillis"]], 0),
                            "VerticalAccuracyMeters": _safe_float(parts[fix_idx["VerticalAccuracyMeters"]]),
                        }
                    )

            elif line.startswith("Raw,") and raw_cols:
                parts = line.rstrip("\r\n").split(",")
                ct_i = raw_idx["ConstellationType"]
                if len(parts) <= ct_i or parts[ct_i] != target_ct_str:
                    continue

                svid = _safe_int(parts[raw_idx["Svid"]], -1)
                freq = _safe_float(parts[raw_idx["CarrierFrequencyHz"]], 0.0)
                time_nanos = _safe_int(parts[raw_idx["TimeNanos"]], 0)
                full_bias_nanos = _safe_int(parts[raw_idx["FullBiasNanos"]], 0)
                bias_nanos = _safe_float(parts[raw_idx["BiasNanos"]], 0.0)
                time_offset_nanos = _safe_float(parts[raw_idx["TimeOffsetNanos"]], 0.0)
                sv_time_nanos = _safe_int(parts[raw_idx["ReceivedSvTimeNanos"]], 0)
                state = _safe_int(parts[raw_idx["State"]], 0)
                adr_state = _safe_int(parts[raw_idx["AccumulatedDeltaRangeState"]], 0)

                valid_tow = bool((state & STATE_CODE_LOCK) and ((state & STATE_TOW_DECODED) or (state & STATE_TOW_KNOWN)))
                valid_adr = bool(adr_state & ADR_STATE_VALID)

                pr_m = (
                    compute_pseudorange_m(
                        time_nanos=time_nanos,
                        full_bias_nanos=full_bias_nanos,
                        received_sv_time_nanos=sv_time_nanos,
                        time_offset_nanos=time_offset_nanos,
                        bias_nanos=bias_nanos,
                    )
                    if valid_tow
                    else np.nan
                )

                st_info = current_status.get((svid, freq))
                if st_info is None:
                    # Fallback match by svid only if frequency differs slightly
                    for (k_sv, _), val in current_status.items():
                        if k_sv == svid:
                            st_info = val
                            break
                if st_info is None:
                    az, el, used, has_alm, has_eph, st_cn0 = (np.nan, np.nan, 0, 0, 0, np.nan)
                else:
                    az, el, used, has_alm, has_eph, st_cn0 = st_info

                navic_rows.append(
                    {
                        "session_id": session_id,
                        "dataset_group": log_info["dataset_group"],
                        "has_inclination": log_info["has_inclination"],
                        "inclination_deg": log_info["inclination_deg"],
                        "utcTimeMillis": _safe_int(parts[raw_idx["utcTimeMillis"]], 0),
                        "TimeNanos": time_nanos,
                        "FullBiasNanos": full_bias_nanos,
                        "BiasNanos": bias_nanos,
                        "TimeOffsetNanos": time_offset_nanos,
                        "DriftNanosPerSecond": _safe_float(parts[raw_idx["DriftNanosPerSecond"]]),
                        "HardwareClockDiscontinuityCount": _safe_int(parts[raw_idx["HardwareClockDiscontinuityCount"]], 0),
                        "Svid": svid,
                        "State": state,
                        "ReceivedSvTimeNanos": sv_time_nanos,
                        "ReceivedSvTimeUncertaintyNanos": _safe_float(parts[raw_idx["ReceivedSvTimeUncertaintyNanos"]]),
                        "Cn0DbHz": _safe_float(parts[raw_idx["Cn0DbHz"]]),
                        "BasebandCn0DbHz": _safe_float(parts[raw_idx["BasebandCn0DbHz"]]),
                        "SnrInDb": _safe_float(parts[raw_idx["SnrInDb"]]),
                        "AgcDb": _safe_float(parts[raw_idx["AgcDb"]]),
                        "PseudorangeRateMetersPerSecond": _safe_float(parts[raw_idx["PseudorangeRateMetersPerSecond"]]),
                        "PseudorangeRateUncertaintyMetersPerSecond": _safe_float(
                            parts[raw_idx["PseudorangeRateUncertaintyMetersPerSecond"]]
                        ),
                        "AccumulatedDeltaRangeState": adr_state,
                        "AccumulatedDeltaRangeMeters": _safe_float(parts[raw_idx["AccumulatedDeltaRangeMeters"]]),
                        "AccumulatedDeltaRangeUncertaintyMeters": _safe_float(
                            parts[raw_idx["AccumulatedDeltaRangeUncertaintyMeters"]]
                        ),
                        "CarrierFrequencyHz": freq,
                        "MultipathIndicator": _safe_int(parts[raw_idx["MultipathIndicator"]], 0),
                        "CodeType": parts[raw_idx["CodeType"]] if "CodeType" in raw_idx else "",
                        "pseudorange_m": pr_m,
                        "valid_tow": valid_tow,
                        "valid_adr": valid_adr,
                        "AzimuthDegrees": az,
                        "ElevationDegrees": el,
                        "UsedInFix": used,
                        "HasAlmanacData": has_alm,
                        "HasEphemerisData": has_eph,
                        "status_cn0_dbhz": st_cn0,
                        "yawDeg": latest_orient[0],
                        "rollDeg": latest_orient[1],
                        "pitchDeg": latest_orient[2],
                    }
                )

    df_navic = pd.DataFrame(navic_rows)
    df_fix = pd.DataFrame(fix_rows)
    return df_navic, df_fix


def parse_all_logs(
    raw_data_dir: Path = RAW_DATA_DIR,
    force: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse all GnssLogger logs and persist consolidated NavIC and Fix tables."""
    ensure_dirs()
    if not force and RAW_NAVIC_CSV.exists() and FIXES_CSV.exists() and SESSION_SUMMARY_CSV.exists():
        logger.info("Loading cached parsed datasets from %s", RAW_NAVIC_CSV)
        df_navic = load_parsed_navic()
        df_fixes = pd.read_csv(FIXES_CSV, compression="gzip")
        df_summary = pd.read_csv(SESSION_SUMMARY_CSV)
        return df_navic, df_fixes, df_summary

    log_infos = discover_gnss_logs(raw_data_dir)
    navic_frames: List[pd.DataFrame] = []
    fix_frames: List[pd.DataFrame] = []
    summary_rows: List[Dict] = []

    for i, info in enumerate(log_infos, start=1):
        logger.info("[%d/%d] Parsing %s (%s MB)", i, len(log_infos), info["session_id"], info["file_size_mb"])
        df_n, df_f = parse_single_gnss_log(info)
        n_rows = len(df_n)
        n_valid = int((df_n["valid_tow"] & df_n["valid_adr"]).sum()) if n_rows else 0
        n_el = int(((df_n["valid_tow"] & df_n["valid_adr"]) & (df_n["ElevationDegrees"] > 0)).sum()) if n_rows else 0
        summary_rows.append(
            {
                "session_id": info["session_id"],
                "dataset_group": info["dataset_group"],
                "has_inclination": info["has_inclination"],
                "inclination_deg": info["inclination_deg"],
                "file_size_mb": info["file_size_mb"],
                "navic_raw_rows": n_rows,
                "navic_valid_tow_adr": n_valid,
                "navic_valid_with_el": n_el,
                "gps_fix_rows": int((df_f["Provider"] == "GPS").sum()) if len(df_f) else 0,
                "flp_fix_rows": int((df_f["Provider"] == "FLP").sum()) if len(df_f) else 0,
            }
        )
        if n_rows > 0:
            navic_frames.append(df_n)
        if len(df_f) > 0:
            fix_frames.append(df_f)

    df_navic = pd.concat(navic_frames, ignore_index=True) if navic_frames else pd.DataFrame()
    df_fixes = pd.concat(fix_frames, ignore_index=True) if fix_frames else pd.DataFrame()
    df_summary = pd.DataFrame(summary_rows)

    df_navic.to_csv(RAW_NAVIC_CSV, index=False, compression="gzip")
    df_fixes.to_csv(FIXES_CSV, index=False, compression="gzip")
    df_summary.to_csv(SESSION_SUMMARY_CSV, index=False)
    logger.info("Saved %d NavIC rows to %s", len(df_navic), RAW_NAVIC_CSV)
    return df_navic, df_fixes, df_summary


def load_parsed_navic(path: Path = RAW_NAVIC_CSV) -> pd.DataFrame:
    """Load parsed NavIC CSV while preserving 64-bit integer clock fields."""
    int64_cols = {
        "utcTimeMillis": "int64",
        "TimeNanos": "int64",
        "FullBiasNanos": "int64",
        "ReceivedSvTimeNanos": "int64",
    }
    return pd.read_csv(path, compression="gzip", dtype=int64_cols)
