from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .statistics import benjamini_hochberg, lag1_autocorrelation


def monthly_to_annual_mam(
    frame: pd.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pd.DataFrame:
    required = set(group_columns + ["year", "month", value_column])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    mam = frame[frame["month"].isin([3, 4, 5])].copy()
    return (
        mam.groupby(group_columns + ["year"], as_index=False)[value_column]
        .mean()
        .rename(columns={value_column: "annual_mam"})
    )


def trend_test(year: np.ndarray, values: np.ndarray, minimum_years: int = 14) -> dict[str, float]:
    year = np.asarray(year, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(year) & np.isfinite(values)
    year, values = year[valid], values[valid]
    if values.size < minimum_years:
        return {"sen_slope": np.nan, "tau": np.nan, "p": np.nan, "n_years": float(values.size)}

    slope = float(stats.theilslopes(values, year).slope)
    detrended = values - slope * year
    rho = max(0.0, lag1_autocorrelation(detrended))
    if rho > 0 and values.size >= 4:
        prewhitened = detrended[1:] - rho * detrended[:-1]
        adjusted_year = year[1:]
        adjusted = prewhitened + slope * adjusted_year
    else:
        adjusted = values
        adjusted_year = year
    test = stats.kendalltau(adjusted_year, adjusted)
    return {
        "sen_slope": slope,
        "tau": float(test.statistic),
        "p": float(test.pvalue),
        "n_years": float(values.size),
    }


def trend_by_group(
    annual_frame: pd.DataFrame,
    group_columns: list[str],
    value_column: str = "annual_mam",
    minimum_years: int = 14,
) -> pd.DataFrame:
    records = []
    for key, group in annual_frame.groupby(group_columns, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_columns, key))
        record.update(trend_test(group["year"], group[value_column], minimum_years))
        records.append(record)
    result = pd.DataFrame(records)
    result["q_bh"] = benjamini_hochberg(result["p"].to_numpy())
    return result
