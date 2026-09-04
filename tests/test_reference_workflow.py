from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfdi_reference.core import calculate_index, fit_all_edges  # noqa: E402


class ReferenceWorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.analysis = {
            "dau_codes": ["NASAR", "LP", "SCB", "HHHP", "MLYP"],
            "study_year_start": 2003,
            "study_year_end": 2022,
            "doys": [60],
            "bin_widths": [0.1],
            "percentile_pairs": [[90, 10]],
            "minimum_bin_samples": 10,
            "minimum_edge_points": 4,
            "lst_min": -10.0,
            "lst_max": 60.0,
            "clip_index_to_unit_interval": True,
        }
        rng = np.random.default_rng(42)
        rows = []
        for dau_number, dau in enumerate(self.analysis["dau_codes"]):
            for vi_center in (0.15, 0.35, 0.55, 0.75):
                for sample_number in range(30):
                    vi = vi_center + rng.normal(0, 0.01)
                    wet = 12.0 - 2.0 * vi + dau_number * 0.1
                    dry = 32.0 - 4.0 * vi + dau_number * 0.1
                    fraction = sample_number / 29
                    lst = wet + fraction * (dry - wet) + rng.normal(0, 0.05)
                    rows.append(
                        {
                            "index": "TFDI",
                            "dau": dau,
                            "doy": 60,
                            "year": 2003 + sample_number % 20,
                            "vi": vi,
                            "lst": lst,
                        }
                    )
        self.samples = pd.DataFrame(rows)

    def test_five_dau_fit_and_index_calculation(self) -> None:
        fitted = fit_all_edges(self.samples, self.analysis)
        self.assertEqual(set(fitted["dau"]), set(self.analysis["dau_codes"]))
        self.assertEqual(len(fitted), 5)
        calculated = calculate_index(self.samples, fitted, self.analysis)
        self.assertTrue(calculated["drought_index"].between(0, 1).all())

    def test_unknown_dau_is_rejected(self) -> None:
        invalid = self.samples.copy()
        invalid.loc[0, "dau"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "Unexpected DAU"):
            fit_all_edges(invalid, self.analysis)


if __name__ == "__main__":
    unittest.main()
