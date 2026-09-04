from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"index", "dau", "doy", "year", "vi", "lst"}


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["_base_dir"] = str(config_path.parent)
    return config


def resolve_config_path(config: dict[str, Any], value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(config["_base_dir"]) / path
    return path.resolve()


def validate_samples(samples: pd.DataFrame, analysis: dict[str, Any]) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(samples.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    expected_daus = set(analysis["dau_codes"])
    observed_daus = set(samples["dau"].dropna().astype(str).unique())
    unexpected = observed_daus - expected_daus
    if unexpected:
        raise ValueError(f"Unexpected DAU labels: {sorted(unexpected)}")

    clean = samples.copy()
    for column in ("doy", "year", "vi", "lst"):
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean = clean.dropna(subset=list(REQUIRED_COLUMNS))
    clean = clean[
        clean["year"].between(analysis["study_year_start"], analysis["study_year_end"])
        & clean["doy"].isin(analysis["doys"])
        & clean["lst"].between(analysis["lst_min"], analysis["lst_max"])
    ]
    if clean.empty:
        raise ValueError("No valid samples remain after quality control")
    return clean


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    prediction = slope * x + intercept
    residual = float(np.sum((y - prediction) ** 2))
    total = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - residual / total if total > 0 else np.nan
    return float(slope), float(intercept), float(r2)


def fit_group_edges(group: pd.DataFrame, analysis: dict[str, Any]) -> dict[str, Any]:
    vi = group["vi"].to_numpy(dtype=float)
    lst = group["lst"].to_numpy(dtype=float)
    minimum_edge_points = int(analysis.get("minimum_edge_points", 4))
    best: dict[str, Any] | None = None

    for width in analysis["bin_widths"]:
        lower_bound = np.floor(np.nanmin(vi) / width) * width
        upper_bound = np.ceil(np.nanmax(vi) / width) * width
        edges = np.arange(lower_bound, upper_bound + width, width)
        if edges.size < 3:
            continue
        bin_id = np.digitize(vi, edges, right=False) - 1

        for upper_pct, lower_pct in analysis["percentile_pairs"]:
            x_values, dry_values, wet_values = [], [], []
            for current_bin in range(edges.size - 1):
                selected = lst[bin_id == current_bin]
                if selected.size < analysis["minimum_bin_samples"]:
                    continue
                x_values.append((edges[current_bin] + edges[current_bin + 1]) / 2)
                dry_values.append(np.percentile(selected, upper_pct))
                wet_values.append(np.percentile(selected, lower_pct))
            if len(x_values) < minimum_edge_points:
                continue

            x = np.asarray(x_values)
            dry_slope, dry_intercept, dry_r2 = _linear_fit(x, np.asarray(dry_values))
            wet_slope, wet_intercept, wet_r2 = _linear_fit(x, np.asarray(wet_values))
            score = float(dry_r2 + wet_r2)
            candidate = {
                "bin_width": width,
                "upper_percentile": upper_pct,
                "lower_percentile": lower_pct,
                "valid_bins": len(x_values),
                "dry_slope": dry_slope,
                "dry_intercept": dry_intercept,
                "dry_r2": dry_r2,
                "wet_slope": wet_slope,
                "wet_intercept": wet_intercept,
                "wet_r2": wet_r2,
                "score": score,
                "sample_count": len(group),
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate

    if best is None:
        raise ValueError(
            "No parameter combination produced the configured minimum number "
            "of valid dry- and wet-edge points"
        )
    return best


def fit_all_edges(samples: pd.DataFrame, analysis: dict[str, Any]) -> pd.DataFrame:
    clean = validate_samples(samples, analysis)
    records = []
    for (index_name, dau, doy), group in clean.groupby(["index", "dau", "doy"], sort=True):
        fitted = fit_group_edges(group, analysis)
        records.append({"index": index_name, "dau": dau, "doy": int(doy), **fitted})
    return pd.DataFrame.from_records(records)


def calculate_index(
    samples: pd.DataFrame,
    fitted_edges: pd.DataFrame,
    analysis: dict[str, Any],
) -> pd.DataFrame:
    clean = validate_samples(samples, analysis)
    keys = ["index", "dau", "doy"]
    merged = clean.merge(fitted_edges, on=keys, how="left", validate="many_to_one")
    if merged["dry_slope"].isna().any():
        raise ValueError("Some sample groups do not have fitted edges")
    merged["dry_edge_lst"] = merged["dry_slope"] * merged["vi"] + merged["dry_intercept"]
    merged["wet_edge_lst"] = merged["wet_slope"] * merged["vi"] + merged["wet_intercept"]
    denominator = merged["dry_edge_lst"] - merged["wet_edge_lst"]
    merged["drought_index"] = np.where(
        np.abs(denominator) > np.finfo(float).eps,
        (merged["lst"] - merged["wet_edge_lst"]) / denominator,
        np.nan,
    )
    if analysis.get("clip_index_to_unit_interval", True):
        merged["drought_index"] = merged["drought_index"].clip(0.0, 1.0)
    return merged
