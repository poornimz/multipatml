"""Central configuration, constants, paths, and schema definitions."""

from pathlib import Path

# Repository paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_ROOT / "NavICGNSS android raw measurments" / "NavICGNSS android raw measurments"
GROUND_TRUTH_FILE = RAW_DATA_DIR / "ublox_ground_truth_positions.txt"

PROCESSED_DIR = DATA_ROOT / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Physical & GNSS constants
C_MPS = 299_792_458.0
WEEK_NANOS = 604_800 * 1_000_000_000
NAVIC_CONSTELLATION_TYPE = 7
NAVIC_L5_FREQ_HZ = 1_176_450_050.0
GPS_L1_FREQ_HZ = 1_575_420_030.0

# Android GnssMeasurement State bitmasks
STATE_CODE_LOCK = 1 << 0
STATE_BIT_SYNC = 1 << 1
STATE_SUBFRAME_SYNC = 1 << 2
STATE_TOW_DECODED = 1 << 3
STATE_TOW_KNOWN = 1 << 14

# Android AccumulatedDeltaRangeState bitmasks
ADR_STATE_VALID = 1 << 0
ADR_STATE_RESET = 1 << 1
ADR_STATE_CYCLE_SLIP = 1 << 2
ADR_STATE_HALF_CYCLE_RESOLVED = 1 << 3
ADR_STATE_HALF_CYCLE_REPORTED = 1 << 4

# Semantic class mapping (aligned with ISRO NavIC Multipath papers)
CLASS_NAMES = ["LOS", "Multipath", "NLOS"]
CLASS_TO_ID = {"LOS": 0, "Multipath": 1, "NLOS": 2}
ID_TO_CLASS = {0: "LOS", 1: "Multipath", 2: "NLOS"}

# Reproducibility
RANDOM_STATE = 42

# Processed file paths
RAW_NAVIC_CSV = PROCESSED_DIR / "navic_raw.csv.gz"
FIXES_CSV = PROCESSED_DIR / "gnss_fixes.csv.gz"
SESSION_SUMMARY_CSV = PROCESSED_DIR / "session_summary.csv"
FEATURES_CSV = PROCESSED_DIR / "navic_features.csv.gz"
LABELED_CSV = PROCESSED_DIR / "navic_labeled.csv.gz"

# Feature sets
# 1) Clustering features (physical observables matching ISRO papers: CMC, C/N0, Elevation + CMC jitter)
CLUSTERING_FEATURES = [
    "abs_cmc_m",
    "Cn0DbHz",
    "ElevationDegrees",
    "cmc_roll_std_5",
]

# 2) Full feature set for ML/DL benchmarking (mirrors ISRO supervised/DL pipeline)
FULL_MODEL_FEATURES = [
    "cmc_detrended_m",
    "abs_cmc_m",
    "dd_cmc_mps",
    "abs_dd_cmc_mps",
    "cmc_roll_std_5",
    "cmc_roll_std_15",
    "cmc_abs_roll_mean_5",
    "Cn0DbHz",
    "BasebandCn0DbHz",
    "cn0_baseband_diff",
    "cn0_roll_mean_5",
    "cn0_roll_std_5",
    "cn0_diff_1",
    "SnrInDb",
    "snr_cn0_diff",
    "ElevationDegrees",
    "sin_elevation",
    "AzimuthDegrees",
    "cn0_el_resid",
    "pr_prr_diff_mps",
    "abs_pr_prr_diff_mps",
    "pr_unc_m",
    "adr_unc_m",
    "PseudorangeRateUncertaintyMetersPerSecond",
    "AgcDb",
    "MultipathIndicator",
    "UsedInFix",
]

# 3) Receiver-only / single-epoch features (excludes CMC-derived target-proxy features to test leakage-free generalization)
RECEIVER_ONLY_FEATURES = [
    "Cn0DbHz",
    "BasebandCn0DbHz",
    "cn0_baseband_diff",
    "cn0_roll_mean_5",
    "cn0_roll_std_5",
    "cn0_diff_1",
    "SnrInDb",
    "snr_cn0_diff",
    "ElevationDegrees",
    "sin_elevation",
    "AzimuthDegrees",
    "cn0_el_resid",
    "pr_prr_diff_mps",
    "abs_pr_prr_diff_mps",
    "pr_unc_m",
    "adr_unc_m",
    "PseudorangeRateUncertaintyMetersPerSecond",
    "AgcDb",
    "MultipathIndicator",
    "UsedInFix",
]

# Sequence window features for 1D-CNN / BiLSTM deep learning
SEQUENCE_FEATURES = [
    "cmc_detrended_m",
    "abs_cmc_m",
    "dd_cmc_mps",
    "Cn0DbHz",
    "cn0_diff_1",
    "ElevationDegrees",
    "cn0_el_resid",
    "pr_prr_diff_mps",
    "pr_unc_m",
    "adr_unc_m",
]


def ensure_dirs() -> None:
    """Create processed and output directories if they do not exist."""
    for d in (PROCESSED_DIR, OUTPUTS_DIR, MODELS_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
