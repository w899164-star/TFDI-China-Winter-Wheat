from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    result = np.full(values.shape, np.nan)
    valid = np.isfinite(values)
    if not valid.any():
        return result
    p = values[valid]
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.minimum(adjusted, 1.0)
    result[valid] = restored
    return result


def lag1_autocorrelation(values: np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    x = x[valid]
    if x.size < 3 or np.std(x[:-1]) == 0 or np.std(x[1:]) == 0:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def effective_sample_size(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = x.size
    if n < 3:
        return float(n)
    product = lag1_autocorrelation(x) * lag1_autocorrelation(y)
    neff = n * (1.0 - product) / (1.0 + product) if product > -1 else n
    return float(np.clip(neff, 3.0, n))


def autocorrelation_adjusted_pearson(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3:
        return {"r": np.nan, "p": np.nan, "n": float(x.size), "n_eff": np.nan}
    r = float(stats.pearsonr(x, y).statistic)
    n_eff = effective_sample_size(x, y)
    denominator = max(1.0 - r * r, np.finfo(float).eps)
    t_value = r * np.sqrt((n_eff - 2.0) / denominator)
    p = float(2.0 * stats.t.sf(abs(t_value), df=n_eff - 2.0))
    return {"r": r, "p": p, "n": float(x.size), "n_eff": n_eff}


def correlation_by_group(
    frame: pd.DataFrame,
    group_columns: list[str],
    x_column: str,
    y_column: str,
    family_columns: list[str] | None = None,
) -> pd.DataFrame:
    records = []
    for key, group in frame.groupby(group_columns, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_columns, key))
        record.update(autocorrelation_adjusted_pearson(group[x_column], group[y_column]))
        records.append(record)
    result = pd.DataFrame(records)
    if family_columns:
        result["q_bh"] = np.nan
        for _, indexes in result.groupby(family_columns, sort=False).groups.items():
            result.loc[indexes, "q_bh"] = benjamini_hochberg(result.loc[indexes, "p"].to_numpy())
    else:
        result["q_bh"] = benjamini_hochberg(result["p"].to_numpy())
    return result
