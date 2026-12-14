"""End-to-end training & evaluation pipeline for Classical ML and PyTorch DL models."""

from __future__ import annotations

import json
import logging
import time
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLASS_NAMES,
    FULL_MODEL_FEATURES,
    LABELED_CSV,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RECEIVER_ONLY_FEATURES,
    SEQUENCE_FEATURES,
    ensure_dirs,
)
from src.models import (
    PyTorchMLPClassifier,
    PyTorchSequenceClassifier,
    get_classical_models,
)

logger = logging.getLogger(__name__)


def _build_arc_windows(
    df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str = "label_id",
    seq_len: int = 15,
    stride: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding temporal windows (N, T, C) strictly inside continuous carrier-lock arcs."""
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    sess_list: List[str] = []

    for (sess, _svid, _arc), g in df.groupby(["session_id", "Svid", "arc_id"], sort=False):
        if len(g) < seq_len:
            continue
        vals = g[feature_cols].to_numpy(dtype=np.float32)
        labs = g[label_col].to_numpy(dtype=np.int64)
        for end in range(seq_len, len(g) + 1, stride):
            X_list.append(vals[end - seq_len : end])
            y_list.append(int(labs[end - 1]))
            sess_list.append(str(sess))

    if not X_list:
        return (
            np.empty((0, seq_len, len(feature_cols)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=object),
        )
    return np.stack(X_list), np.asarray(y_list, dtype=np.int64), np.asarray(sess_list)


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "precision_los": float(prec[0]),
        "recall_los": float(rec[0]),
        "precision_mp": float(prec[1]),
        "recall_mp": float(rec[1]),
        "precision_nlos": float(prec[2]),
        "recall_nlos": float(rec[2]),
    }


def run_tabular_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    cv_type: str = "stratified",
    n_splits: int = 5,
    include_ann: bool = True,
    svm_max_train: int = 15_000,
    ann_epochs: int = 18,
    scope_name: str = "Global",
    label_col: str = "label_id",
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Run K-fold CV across classical ML models + PyTorch MLP (ANN)."""
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[label_col].to_numpy(dtype=np.int64)
    groups = df["session_id"].to_numpy()

    if cv_type == "grouped":
        splitter = GroupKFold(n_splits=min(n_splits, len(np.unique(groups))))
        splits = list(splitter.split(X, y, groups=groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        splits = list(splitter.split(X, y))

    model_names = list(get_classical_models().keys()) + (["ANN"] if include_ann else [])
    oof_preds: Dict[str, np.ndarray] = {m: np.full(len(df), -1, dtype=np.int64) for m in model_names}
    fold_rows: List[Dict] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx]).astype(np.float32)
        X_te = scaler.transform(X[te_idx]).astype(np.float32)
        y_tr, y_te = y[tr_idx], y[te_idx]

        models = get_classical_models()
        for name, clf in models.items():
            t0 = time.time()
            if name == "SVM" and len(X_tr) > svm_max_train:
                sss = StratifiedShuffleSplit(
                    n_splits=1, train_size=svm_max_train, random_state=RANDOM_STATE + fold_idx
                )
                sub_idx, _ = next(sss.split(X_tr, y_tr))
                clf.fit(X_tr[sub_idx], y_tr[sub_idx])
            else:
                clf.fit(X_tr, y_tr)
            preds = clf.predict(X_te)
            elapsed = time.time() - t0
            oof_preds[name][te_idx] = preds
            metrics = _evaluate_predictions(y_te, preds)
            fold_rows.append(
                {
                    "scope": scope_name,
                    "cv_type": cv_type,
                    "fold": fold_idx,
                    "model": name,
                    "n_train": len(tr_idx),
                    "n_test": len(te_idx),
                    "fit_predict_sec": round(elapsed, 2),
                    **metrics,
                }
            )

        if include_ann:
            t0 = time.time()
            ann = PyTorchMLPClassifier(
                in_features=X_tr.shape[1],
                num_classes=len(CLASS_NAMES),
                epochs=ann_epochs,
                seed=RANDOM_STATE + fold_idx,
            )
            ann.fit(X_tr, y_tr, X_val=X_te, y_val=y_te)
            preds = ann.predict(X_te)
            elapsed = time.time() - t0
            oof_preds["ANN"][te_idx] = preds
            metrics = _evaluate_predictions(y_te, preds)
            fold_rows.append(
                {
                    "scope": scope_name,
                    "cv_type": cv_type,
                    "fold": fold_idx,
                    "model": "ANN",
                    "n_train": len(tr_idx),
                    "n_test": len(te_idx),
                    "fit_predict_sec": round(elapsed, 2),
                    **metrics,
                }
            )
        logger.info("[%s | %s] Completed fold %d/%d", scope_name, cv_type, fold_idx, len(splits))

    return pd.DataFrame(fold_rows), oof_preds


def run_sequence_cv(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    seq_len: int = 15,
    stride: int = 3,
    n_splits: int = 5,
    epochs: int = 20,
) -> pd.DataFrame:
    """Evaluate temporal 1D-CNN + BiGRU model using Session-Grouped 5-Fold CV."""
    cols = feature_cols or SEQUENCE_FEATURES
    X_seq, y_seq, sess_seq = _build_arc_windows(df, cols, seq_len=seq_len, stride=stride)
    if len(X_seq) < 100:
        logger.warning("Too few sequence windows (%d) for 1D-CNN CV.", len(X_seq))
        return pd.DataFrame()

    splitter = GroupKFold(n_splits=min(n_splits, len(np.unique(sess_seq))))
    rows: List[Dict] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(splitter.split(X_seq, y_seq, groups=sess_seq), start=1):
        # Channel-wise standardization fit strictly on training windows
        N_tr, T, C = X_seq[tr_idx].shape
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_seq[tr_idx].reshape(-1, C)).reshape(N_tr, T, C).astype(np.float32)
        N_te = len(te_idx)
        X_te = scaler.transform(X_seq[te_idx].reshape(-1, C)).reshape(N_te, T, C).astype(np.float32)

        t0 = time.time()
        clf = PyTorchSequenceClassifier(in_channels=C, epochs=epochs, seed=RANDOM_STATE + fold_idx)
        clf.fit(X_tr, y_seq[tr_idx], X_te, y_seq[te_idx])
        preds = clf.predict(X_te)
        elapsed = time.time() - t0
        metrics = _evaluate_predictions(y_seq[te_idx], preds)
        rows.append(
            {
                "scope": "Global_Sequence",
                "cv_type": "grouped",
                "fold": fold_idx,
                "model": "1D-CNN-BiGRU",
                "n_train": N_tr,
                "n_test": N_te,
                "fit_predict_sec": round(elapsed, 2),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def run_inclination_domain_shift(
    df: pd.DataFrame,
    feature_cols: List[str],
    label_col: str = "label_id",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train on flat (no-inclination) sessions and evaluate on each inclination angle."""
    train_df = df[~df["has_inclination"].astype(bool)].copy()
    test_df = df[df["has_inclination"].astype(bool)].copy()
    if len(train_df) == 0 or len(test_df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=np.float32))
    y_tr = train_df[label_col].to_numpy(dtype=np.int64)
    X_te = scaler.transform(test_df[feature_cols].to_numpy(dtype=np.float32))
    y_te = test_df[label_col].to_numpy(dtype=np.int64)

    models = get_classical_models()
    ann = PyTorchMLPClassifier(in_features=X_tr.shape[1], epochs=30, seed=RANDOM_STATE)

    # Fit RF, SVM (subsampled), LR, NB, DT, KNN, ANN
    fitted: Dict[str, object] = {}
    for name, clf in models.items():
        if name == "SVM" and len(X_tr) > 22_000:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=22_000, random_state=RANDOM_STATE)
            sub_idx, _ = next(sss.split(X_tr, y_tr))
            clf.fit(X_tr[sub_idx], y_tr[sub_idx])
        else:
            clf.fit(X_tr, y_tr)
        fitted[name] = clf
    ann.fit(X_tr, y_tr)
    fitted["ANN"] = ann

    rows: List[Dict] = []
    for inc_deg, g in test_df.groupby("inclination_deg"):
        mask = (test_df["inclination_deg"] == inc_deg).to_numpy()
        X_g = X_te[mask]
        y_g = y_te[mask]
        for name, clf in fitted.items():
            preds = clf.predict(X_g)
            m = _evaluate_predictions(y_g, preds)
            rows.append(
                {
                    "inclination_deg": float(inc_deg),
                    "model": name,
                    "n_samples": int(len(g)),
                    **m,
                }
            )

    # Overall across all inclination sessions
    pred_records = test_df[["session_id", "Svid", "utcTimeMillis", "inclination_deg", label_col]].copy()
    for name, clf in fitted.items():
        preds = clf.predict(X_te)
        pred_records[f"pred_{name}"] = preds
        m = _evaluate_predictions(y_te, preds)
        rows.append({"inclination_deg": -1.0, "model": name, "n_samples": len(test_df), **m})

    return pd.DataFrame(rows), pred_records


def train_and_save_all(
    df_labeled: Optional[pd.DataFrame] = None,
    per_prn_list: Tuple[int, ...] = (2, 6, 9, 10),
) -> Dict:
    """Run the full supervised ML & DL benchmark suite and save artifacts."""
    ensure_dirs()
    df = (
        df_labeled
        if df_labeled is not None
        else pd.read_csv(LABELED_CSV, compression="gzip")
    )

    logger.info("=== Suite A: 5-Fold Stratified CV (Global, Full Features) ===")
    df_5fold, oof_global = run_tabular_cv(
        df, FULL_MODEL_FEATURES, cv_type="stratified", n_splits=5, scope_name="Global"
    )
    summary_5fold = (
        df_5fold.groupby("model")[["accuracy", "macro_f1", "weighted_f1", "fit_predict_sec"]]
        .agg(["mean", "std"])
    )
    df_5fold.to_csv(METRICS_DIR / "benchmark_5fold_cv.csv", index=False)

    # Confusion matrix for ANN & RF on Global 5-fold OOF
    cm_ann = confusion_matrix(df["label_id"].to_numpy(), oof_global["ANN"], labels=[0, 1, 2])
    cm_rf = confusion_matrix(df["label_id"].to_numpy(), oof_global["RF"], labels=[0, 1, 2])

    # Per-PRN 5-Fold Stratified CV (matching ISRO PRN-2, 6, 9, 10 tables)
    logger.info("=== Suite A2: Per-PRN 5-Fold Stratified CV ===")
    per_prn_frames: List[pd.DataFrame] = []
    for prn in per_prn_list:
        sub = df[df["Svid"] == prn].reset_index(drop=True)
        if len(sub) < 300 or sub["label_id"].nunique() < 2:
            continue
        res_prn, _ = run_tabular_cv(
            sub,
            FULL_MODEL_FEATURES,
            cv_type="stratified",
            n_splits=5,
            scope_name=f"PRN_{prn}",
        )
        per_prn_frames.append(res_prn)
    df_per_prn = pd.concat(per_prn_frames, ignore_index=True) if per_prn_frames else pd.DataFrame()
    df_per_prn.to_csv(METRICS_DIR / "per_prn_5fold_cv.csv", index=False)

    # Suite B: Session-Grouped CV (Leakage-free) on BOTH Full & Receiver-Only features
    logger.info("=== Suite B: Session-Grouped 5-Fold CV (Full vs Receiver-Only Features) ===")
    df_grp_full, oof_grp_full = run_tabular_cv(
        df, FULL_MODEL_FEATURES, cv_type="grouped", n_splits=5, scope_name="Global_Full"
    )
    df_grp_rx, oof_grp_rx = run_tabular_cv(
        df, RECEIVER_ONLY_FEATURES, cv_type="grouped", n_splits=5, scope_name="Global_ReceiverOnly"
    )
    df_seq = run_sequence_cv(df, SEQUENCE_FEATURES, seq_len=15, stride=5, n_splits=5, epochs=12)

    df_grouped = pd.concat([df_grp_full, df_grp_rx, df_seq], ignore_index=True)
    df_grouped.to_csv(METRICS_DIR / "session_grouped_cv.csv", index=False)

    # Attach Session-Grouped OOF predictions (leakage-free!) for Stage 5 positioning validation
    df_with_preds = df.copy()
    df_with_preds["oof_pred_ann_full"] = oof_grp_full["ANN"]
    df_with_preds["oof_pred_rf_full"] = oof_grp_full["RF"]
    df_with_preds["oof_pred_ann_rx"] = oof_grp_rx["ANN"]
    df_with_preds["oof_pred_rf_rx"] = oof_grp_rx["RF"]
    df_with_preds.to_csv(METRICS_DIR / "navic_with_oof_predictions.csv.gz", index=False, compression="gzip")

    # Suite C: Cross-Domain Generalization (Flat -> Inclination)
    logger.info("=== Suite C: Cross-Domain Generalization (Flat -> Inclination) ===")
    df_inc_full, _ = run_inclination_domain_shift(df, FULL_MODEL_FEATURES)
    df_inc_full["feature_set"] = "full"
    df_inc_rx, _ = run_inclination_domain_shift(df, RECEIVER_ONLY_FEATURES)
    df_inc_rx["feature_set"] = "receiver_only"
    df_inc = pd.concat([df_inc_full, df_inc_rx], ignore_index=True)
    df_inc.to_csv(METRICS_DIR / "inclination_generalization.csv", index=False)

    # Train & persist final production models (ANN + RF + Scaler on full dataset)
    logger.info("=== Fitting Final Production Models (Full & Receiver-Only) ===")
    prod_scaler_full = StandardScaler()
    X_all_full = prod_scaler_full.fit_transform(df[FULL_MODEL_FEATURES].to_numpy(dtype=np.float32))
    y_all = df["label_id"].to_numpy(dtype=np.int64)

    prod_rf = get_classical_models()["RF"].fit(X_all_full, y_all)
    prod_ann = PyTorchMLPClassifier(in_features=X_all_full.shape[1], epochs=35, seed=RANDOM_STATE)
    prod_ann.fit(X_all_full, y_all)

    joblib.dump(prod_scaler_full, MODELS_DIR / "scaler_full.joblib")
    joblib.dump(prod_rf, MODELS_DIR / "rf_full.joblib")
    torch.save(
        {
            "state_dict": prod_ann.model.state_dict(),
            "in_features": X_all_full.shape[1],
            "features": FULL_MODEL_FEATURES,
            "class_names": CLASS_NAMES,
            "history": prod_ann.history_,
        },
        MODELS_DIR / "ann_full.pt",
    )

    # Save Receiver-Only ANN & RF as well (real-time single-epoch deployment without CMC arc lag)
    prod_scaler_rx = StandardScaler()
    X_all_rx = prod_scaler_rx.fit_transform(df[RECEIVER_ONLY_FEATURES].to_numpy(dtype=np.float32))
    prod_rf_rx = get_classical_models()["RF"].fit(X_all_rx, y_all)
    prod_ann_rx = PyTorchMLPClassifier(in_features=X_all_rx.shape[1], epochs=35, seed=RANDOM_STATE)
    prod_ann_rx.fit(X_all_rx, y_all)
    joblib.dump(prod_scaler_rx, MODELS_DIR / "scaler_rx.joblib")
    joblib.dump(prod_rf_rx, MODELS_DIR / "rf_rx.joblib")
    torch.save(
        {
            "state_dict": prod_ann_rx.model.state_dict(),
            "in_features": X_all_rx.shape[1],
            "features": RECEIVER_ONLY_FEATURES,
            "class_names": CLASS_NAMES,
            "history": prod_ann_rx.history_,
        },
        MODELS_DIR / "ann_rx.pt",
    )

    report = {
        "n_samples": int(len(df)),
        "class_distribution": df["label_name"].value_counts().to_dict(),
        "confusion_matrix_ann_5fold": cm_ann.tolist(),
        "confusion_matrix_rf_5fold": cm_rf.tolist(),
        "global_5fold_summary": {
            m: {
                "accuracy_mean": float(summary_5fold.loc[m, ("accuracy", "mean")]),
                "accuracy_std": float(summary_5fold.loc[m, ("accuracy", "std")]),
                "macro_f1_mean": float(summary_5fold.loc[m, ("macro_f1", "mean")]),
            }
            for m in summary_5fold.index
        },
    }
    (METRICS_DIR / "training_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved all training metrics and model artifacts to %s", MODELS_DIR)
    return {
        "df_5fold": df_5fold,
        "df_per_prn": df_per_prn,
        "df_grouped": df_grouped,
        "df_inclination": df_inc,
        "df_with_preds": df_with_preds,
        "report": report,
    }
