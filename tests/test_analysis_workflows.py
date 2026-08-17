from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfdi_reference.preprocessing import aggregate_overlapping_8day_to_month  # noqa: E402
from tfdi_reference.sem_model import fit_observed_variable_sem  # noqa: E402
from tfdi_reference.statistics import benjamini_hochberg, correlation_by_group  # noqa: E402
from tfdi_reference.trend import monthly_to_annual_mam, trend_by_group  # noqa: E402


class AnalysisWorkflowTest(unittest.TestCase):
    def test_weighted_monthly_aggregation(self) -> None:
        frame = pd.DataFrame(
            {
                "pixel_id": [1, 1],
                "year": [2003, 2003],
                "month": [3, 3],
                "overlap_days": [3, 5],
                "value": [0.2, 0.6],
            }
        )
        result = aggregate_overlapping_8day_to_month(frame, "value", ["pixel_id"])
        self.assertAlmostEqual(float(result.iloc[0]["value"]), 0.45)

    def test_fdr_and_adjusted_correlation(self) -> None:
        q = benjamini_hochberg(np.array([0.01, 0.02, 0.20]))
        self.assertTrue(np.allclose(q, [0.03, 0.03, 0.20]))
        frame = pd.DataFrame(
            {
                "pixel_id": np.repeat([1, 2], 20),
                "x": np.tile(np.arange(20), 2),
                "y": np.concatenate([np.arange(20), -np.arange(20)]),
            }
        )
        result = correlation_by_group(frame, ["pixel_id"], "x", "y", None)
        self.assertEqual(len(result), 2)
        self.assertTrue((result["n_eff"] >= 3).all())

    def test_mam_trend(self) -> None:
        rows = []
        for year in range(2003, 2023):
            for month in (3, 4, 5):
                rows.append({"pixel_id": 1, "year": year, "month": month, "value": year - 2000})
        annual = monthly_to_annual_mam(pd.DataFrame(rows), "value", ["pixel_id"])
        result = trend_by_group(annual, ["pixel_id"])
        self.assertAlmostEqual(float(result.iloc[0]["sen_slope"]), 1.0)

    def test_observed_path_model(self) -> None:
        rng = np.random.default_rng(9)
        n = 300
        pre = rng.normal(size=n)
        ssr = rng.normal(size=n)
        lst = 0.6 * ssr - 0.3 * pre + rng.normal(scale=0.3, size=n)
        sif = -0.4 * lst + 0.2 * pre + rng.normal(scale=0.3, size=n)
        tfdi = 0.5 * lst - 0.4 * sif - 0.2 * pre + rng.normal(scale=0.3, size=n)
        frame = pd.DataFrame({"Pre": pre, "SSR": ssr, "LST": lst, "SIF": sif, "TFDI": tfdi})
        result = fit_observed_variable_sem(frame, ["Pre", "SSR"])
        self.assertEqual(set(result.total_effects["driver"]), {"Pre", "SSR"})
        self.assertIn("total_effect", result.total_effects.columns)


if __name__ == "__main__":
    unittest.main()
