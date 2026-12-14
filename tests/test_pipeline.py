"""Unit and integration tests for the NavIC Multipath ML/DL pipeline."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import map_clusters_to_semantic_labels
from src.config import C_MPS, FULL_MODEL_FEATURES, WEEK_NANOS
from src.features import engineer_features
from src.models import NavIC1DCNN, NavICMLP, PyTorchMLPClassifier
from src.parser import compute_pseudorange_m, parse_ground_truth_positions
from src.positioning import geodetic_to_enu


class TestParserAndPhysics(unittest.TestCase):
    def test_pseudorange_precision_int64(self):
        # Verify 19-digit FullBiasNanos arithmetic preserves sub-meter precision
        tn = 128_425_000_000
        fb = -1_407_752_357_575_000_064
        t_rx_tow = (tn - fb) % WEEK_NANOS
        svt = t_rx_tow - 120_000_000  # 120 ms propagation delay (~35,975 km)
        pr1 = compute_pseudorange_m(tn, fb, svt)
        pr2 = compute_pseudorange_m(tn + 10, fb, svt)  # +10 ns = +2.9979 m
        self.assertAlmostEqual(pr2 - pr1, 10e-9 * C_MPS, places=4)
        self.assertGreater(pr1, 3.5e7)

    def test_ground_truth_parser(self):
        gt = parse_ground_truth_positions()
        self.assertEqual(len(gt), 2)
        self.assertTrue((gt["longitude_deg"] < 75.0).all())
        self.assertTrue((gt["latitude_deg"] > 18.0).all())


class TestFeaturesAndClustering(unittest.TestCase):
    def _make_synthetic_navic(self, n_epochs: int = 40) -> pd.DataFrame:
        rng = np.random.RandomState(42)
        rows = []
        for svid, el, cn0_base in [(2, 35.0, 31.0), (9, 68.0, 38.0), (10, 25.0, 34.0)]:
            for t in range(n_epochs):
                drift = 200.0 * t
                pr = 3.7e7 + drift + rng.normal(0.0, 0.8 if svid == 9 else 2.5)
                adr = -30000.0 + drift * 0.0  # absorbed into epoch common drift in test
                rows.append(
                    {
                        "session_id": "test_sess",
                        "dataset_group": "no_inclination",
                        "has_inclination": False,
                        "inclination_deg": 0.0,
                        "utcTimeMillis": 1_723_717_268_000 + t * 1000,
                        "TimeNanos": 128_425_000_000 + t * 1_000_000_000,
                        "FullBiasNanos": -1_407_752_357_575_000_064,
                        "BiasNanos": 0.0,
                        "TimeOffsetNanos": 0.0,
                        "DriftNanosPerSecond": -1400.0,
                        "HardwareClockDiscontinuityCount": 0,
                        "Svid": svid,
                        "State": 16431,
                        "ReceivedSvTimeNanos": 382_885_870_000_000,
                        "ReceivedSvTimeUncertaintyNanos": 40.0,
                        "Cn0DbHz": cn0_base + rng.normal(0.0, 0.5),
                        "BasebandCn0DbHz": cn0_base,
                        "SnrInDb": cn0_base - 18.0,
                        "AgcDb": 6.0,
                        "PseudorangeRateMetersPerSecond": 0.0,
                        "PseudorangeRateUncertaintyMetersPerSecond": 0.15,
                        "AccumulatedDeltaRangeState": 25,
                        "AccumulatedDeltaRangeMeters": adr,
                        "AccumulatedDeltaRangeUncertaintyMeters": 0.0005,
                        "CarrierFrequencyHz": 1_176_450_050.0,
                        "MultipathIndicator": 0,
                        "CodeType": "I",
                        "pseudorange_m": pr,
                        "valid_tow": True,
                        "valid_adr": True,
                        "AzimuthDegrees": 180.0,
                        "ElevationDegrees": el,
                        "UsedInFix": 1,
                        "HasAlmanacData": 1,
                        "HasEphemerisData": 1,
                        "status_cn0_dbhz": cn0_base,
                        "yawDeg": 0.0,
                        "rollDeg": 0.0,
                        "pitchDeg": 0.0,
                    }
                )
        return pd.DataFrame(rows)

    def test_feature_engineering_no_nans(self):
        import tempfile
        df_syn = self._make_synthetic_navic()
        with tempfile.TemporaryDirectory() as tmp:
            out_path = str(Path(tmp) / "feat.csv.gz")
            df_feat = engineer_features(df_syn, require_elevation=True, min_arc_len=4, save_path=out_path)
            self.assertEqual(len(df_feat), 120)
            self.assertEqual(int(df_feat[FULL_MODEL_FEATURES].isna().sum().sum()), 0)

    def test_semantic_cluster_mapping_order(self):
        df = pd.DataFrame(
            {
                "Cn0DbHz": [40.0, 39.0, 32.0, 33.0, 22.0, 23.0],
                "ElevationDegrees": [65.0, 62.0, 35.0, 37.0, 15.0, 18.0],
                "abs_cmc_m": [0.3, 0.4, 1.5, 1.6, 4.5, 5.0],
                "cmc_roll_std_5": [0.2, 0.2, 0.7, 0.8, 2.0, 2.2],
            }
        )
        raw_ids = np.array([2, 2, 0, 0, 1, 1])
        mapped, mapping, _ = map_clusters_to_semantic_labels(df, raw_ids)
        self.assertEqual(mapping[2], 0)  # Best cluster -> LOS (0)
        self.assertEqual(mapping[0], 1)  # Middle cluster -> Multipath (1)
        self.assertEqual(mapping[1], 2)  # Worst cluster -> NLOS (2)
        self.assertListEqual(mapped.tolist(), [0, 0, 1, 1, 2, 2])


class TestModelsAndPositioning(unittest.TestCase):
    def test_pytorch_models_forward_and_fit(self):
        import torch
        rng = np.random.RandomState(42)
        X = rng.randn(120, 10).astype(np.float32)
        y = rng.randint(0, 3, size=120)
        clf = PyTorchMLPClassifier(in_features=10, epochs=3, batch_size=32)
        clf.fit(X, y)
        probs = clf.predict_proba(X[:10])
        self.assertEqual(probs.shape, (10, 3))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-4))

        cnn = NavIC1DCNN(in_channels=10, num_classes=3)
        x_seq = torch.randn(8, 15, 10)
        out = cnn(x_seq)
        self.assertEqual(tuple(out.shape), (8, 3))

    def test_geodetic_to_enu(self):
        e, n, u = geodetic_to_enu(
            np.array([18.563341]), np.array([73.833235]), np.array([517.5]),
            18.563341, 73.833235, 517.5,
        )
        self.assertAlmostEqual(float(e[0]), 0.0, places=5)
        self.assertAlmostEqual(float(n[0]), 0.0, places=5)
        self.assertAlmostEqual(float(u[0]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
