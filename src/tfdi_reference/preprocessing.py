from __future__ import annotations

import pandas as pd


def merge_predictor_tables(
    tables: list[pd.DataFrame],
    keys: list[str],
) -> pd.DataFrame:
    if not tables:
        raise ValueError("At least one table is required")
    merged = tables[0].copy()
    for table in tables[1:]:
        merged = merged.merge(table, on=keys, how="inner", validate="one_to_one")
    return merged


def aggregate_overlapping_8day_to_month(
    frame: pd.DataFrame,
    value_column: str,
    group_columns: list[str],
) -> pd.DataFrame:
    required = set(group_columns + ["year", "month", "overlap_days", value_column])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    valid = frame.dropna(subset=[value_column, "overlap_days"]).copy()
    valid["weighted_value"] = valid[value_column] * valid["overlap_days"]
    grouped = valid.groupby(group_columns + ["year", "month"], as_index=False).agg(
        weighted_sum=("weighted_value", "sum"),
        valid_days=("overlap_days", "sum"),
    )
    grouped[value_column] = grouped["weighted_sum"] / grouped["valid_days"]
    return grouped.drop(columns="weighted_sum")
