# NavIC Multipath Classification — End-to-End ML & Deep Learning Workflow

An end-to-end machine learning and deep learning pipeline for classifying **NavIC (IRNSS L5, 1176.45 MHz)** Android raw GNSS signals into **Line of Sight (LOS)**, **Multipath**, and **Non-Line of Sight (NLOS)** — inspired by ISRO's GNSS multipath research (*Code Minus Carrier + Unsupervised Pseudo-Labeling + Supervised ML / ANN*) and engineered for real smartphone raw measurements.

## Project Structure

```text
multipathml/
├── data/
│   ├── NavICGNSS android raw measurments/   # Raw Android GnssLogger (.txt, .nmea, .24o) & u-blox ground truth
│   └── processed/                           # Cached parsed NavIC observables, features, and clustered labels
├── notebook/
│   ├── parsegnsslogs.ipynb                  # Stage 1: Raw GNSS log & ground truth parsing
│   ├── featureengineeringeda.ipynb          # Stage 2: Arc-detrended CMC, Doppler/C/N0 features & EDA
│   ├── unsupervisedlabeling.ipynb           # Stage 3: K-Means, GMM, BIRCH, Mini-Batch K-Means labeling
│   ├── supervisedmldl.ipynb                 # Stage 4: KNN, SVM, RF, DT, NB, LR, PyTorch ANN & 1D-CNN-BiGRU
│   └── positioningvalidation.ipynb          # Stage 5: Local ENU positioning error impact & quality gating
├── outputs/
│   ├── figures/                             # Generated EDA, cluster, model, and ENU positioning plots
│   ├── metrics/                             # CSV/JSON evaluation tables & OOF predictions
│   └── models/                              # Saved scalers, Random Forest, and PyTorch ANN checkpoints
├── src/
│   ├── config.py                            # Paths, GNSS constants, feature sets, and hyperparameters
│   ├── parser.py                            # Streaming int64-exact GnssLogger parser & u-blox ground truth loader
│   ├── features.py                          # Carrier-lock arc segmentation, clock-drift removal & CMC features
│   ├── clustering.py                        # 4-algorithm clustering suite & physics-based semantic mapping
│   ├── models.py                            # Classical ML models + PyTorch NavICMLP & NavIC1DCNN
│   ├── train.py                             # Stratified 5-fold CV, per-PRN CV, Session-Grouped CV & domain shift
│   ├── positioning.py                       # WGS84-to-ENU conversion & multipath-gated positioning validation
│   └── plotting.py                          # Publication-ready visualization helpers
├── tests/
│   └── test_pipeline.py                     # Unit and integration tests
├── run_pipeline.py                          # Single CLI entrypoint for all or individual stages
└── requirements.txt
```

## Key Engineering & GNSS Domain Highlights

1. **Exact 64-bit Clock Precision (`src/parser.py`)**: Uses arbitrary-precision Python integer arithmetic on `TimeNanos - FullBiasNanos` before `float64` conversion, avoiding IEEE-754 mantissa truncation (~77 m quantization) on 19-digit `FullBiasNanos` values.
2. **Chipset & Clock-Jump Corrections (`src/features.py`)**:
   - Segments continuous carrier-lock arcs across `ADR_STATE_RESET`, `ADR_STATE_CYCLE_SLIP`, `HardwareClockDiscontinuityCount`, `FullBiasNanos` millisecond jumps, and unflagged carrier jumps (`|dd_cmc| > 30 m/s`).
   - Removes the common-mode receiver clock-drift residual across NavIC satellites at each epoch, yielding sub-meter double-differenced CMC rate (`dd_cmc_mps`) and arc-detrended instantaneous multipath (`cmc_detrended_m`).
3. **Physics-Grounded Unsupervised Labeling (`src/clustering.py`)**: Evaluates K-Means, GMM, BIRCH, and Mini-Batch K-Means globally and per-PRN using Silhouette, Calinski-Harabasz, and Davies-Bouldin scores, with winsorized scaling and cluster-balance guards.
4. **Leakage-Free ML & Deep Learning Evaluation (`src/train.py`)**:
   - **Suite A**: 5-Fold Stratified CV (Global & Per-PRN) across `KNN`, `SVM`, `RF`, `DT`, `NB`, `LR`, and PyTorch `ANN (MLP)`.
   - **Suite B**: 5-Fold **Session-Grouped CV** (`GroupKFold`) comparing Full features vs **Receiver-Only** single-epoch features (excluding CMC target proxies), plus temporal **1D-CNN-BiGRU** on sliding arc windows.
   - **Suite C**: Cross-domain generalization from flat (`1_Data with no inclination`) to inclined receiver sessions (`2_Data with inclination`, 0°–180°).
5. **Positioning Impact Validation (`src/positioning.py`)**: Converts `GPS` fix coordinates to local ENU meters against `ublox_ground_truth_positions.txt` and quantifies horizontal RMSE / CEP95 reduction when gating out NLOS-contaminated epochs.

## Quickstart

```bash
# Run full end-to-end pipeline
python run_pipeline.py --stage all

# Or run individual stages
python run_pipeline.py --stage parse
python run_pipeline.py --stage features
python run_pipeline.py --stage cluster
python run_pipeline.py --stage train
python run_pipeline.py --stage position

# Run unit tests
python -m unittest discover -s tests -v
```
