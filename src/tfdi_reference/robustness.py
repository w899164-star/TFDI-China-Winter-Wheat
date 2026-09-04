from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairedEffectResult:
    summary: pd.DataFrame
    block_sensitivity: pd.DataFrame


def summarize_mask_representation(
    frame: pd.DataFrame,
    domain_column: str = "dau",
    mapped_column: str = "mapped_wheat_area_km2",
    retained_column: str = "retained_wheat_area_km2",
) -> pd.DataFrame:
    """Pool annual mapped and retained winter-wheat area by domain."""
    required = {domain_column, mapped_column, retained_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing mask-representation columns: {sorted(missing)}")

    data = frame[list(required)].copy()
    data[mapped_column] = pd.to_numeric(data[mapped_column], errors="coerce")
    data[retained_column] = pd.to_numeric(data[retained_column], errors="coerce")
    data = data.dropna()
    if data.empty or (data[mapped_column] <= 0).any():
        raise ValueError("Mapped area must contain positive finite values")
    if (data[retained_column] < 0).any() or (
        data[retained_column] > data[mapped_column]
    ).any():
        raise ValueError("Retained area must be between zero and mapped area")

    pooled = (
        data.groupby(domain_column, sort=True)[[mapped_column, retained_column]]
        .sum()
        .reset_index()
        .rename(
            columns={
                mapped_column: "mapped_wheat_area_years_km2",
                retained_column: "retained_wheat_area_years_km2",
            }
        )
    )
    pooled["excluded_wheat_area_years_km2"] = (
        pooled["mapped_wheat_area_years_km2"]
        - pooled["retained_wheat_area_years_km2"]
    )
    pooled["retained_percent"] = (
        100.0
        * pooled["retained_wheat_area_years_km2"]
        / pooled["mapped_wheat_area_years_km2"]
    )
    pooled["excluded_percent"] = 100.0 - pooled["retained_percent"]
    total = pooled["mapped_wheat_area_years_km2"].sum()
    pooled["share_of_domains_mapped_area_percent"] = (
        100.0 * pooled["mapped_wheat_area_years_km2"] / total
    )
    return pooled


def _spatial_block_summary(
    delta: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
    block_size_deg: float,
    bootstrap_reps: int,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    if block_size_deg <= 0:
        raise ValueError("Block size must be positive")
    block_x = np.floor((longitude + 180.0) / block_size_deg).astype(np.int64)
    block_y = np.floor((latitude + 90.0) / block_size_deg).astype(np.int64)
    block_id = block_y * 10000 + block_x
    _, inverse = np.unique(block_id, return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    sums = np.bincount(inverse, weights=delta).astype(float)
    negative = np.bincount(inverse, weights=(delta < 0).astype(float))
    n_blocks = len(counts)
    if n_blocks < 2:
        raise ValueError("At least two occupied spatial blocks are required")

    boot_mean = np.empty(bootstrap_reps, dtype=float)
    boot_negative = np.empty(bootstrap_reps, dtype=float)
    batch_size = 250
    for start in range(0, bootstrap_reps, batch_size):
        stop = min(start + batch_size, bootstrap_reps)
        draws = rng.integers(0, n_blocks, size=(stop - start, n_blocks))
        sampled_n = counts[draws].sum(axis=1)
        boot_mean[start:stop] = sums[draws].sum(axis=1) / sampled_n
        boot_negative[start:stop] = (
            100.0 * negative[draws].sum(axis=1) / sampled_n
        )

    return {
        "block_size_deg": float(block_size_deg),
        "n_blocks": int(n_blocks),
        "bootstrap_reps": int(bootstrap_reps),
        "mean_delta_ci025": float(np.quantile(boot_mean, 0.025)),
        "mean_delta_ci975": float(np.quantile(boot_mean, 0.975)),
        "delta_negative_percent_ci025": float(
            np.quantile(boot_negative, 0.025)
        ),
        "delta_negative_percent_ci975": float(
            np.quantile(boot_negative, 0.975)
        ),
    }


def paired_delta_r_by_group(
    frame: pd.DataFrame,
    group_columns: list[str],
    tfdi_column: str = "r_tfdi",
    tvdi_column: str = "r_tvdi",
    longitude_column: str = "longitude",
    latitude_column: str = "latitude",
    block_sizes_deg: tuple[float, ...] = (0.5, 1.0, 2.0),
    primary_block_size_deg: float = 1.0,
    bootstrap_reps: int = 5000,
    random_state: int = 20260903,
) -> PairedEffectResult:
    """Compare paired pixel correlations and quantify spatial uncertainty."""
    required = set(group_columns) | {
        tfdi_column,
        tvdi_column,
        longitude_column,
        latitude_column,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing paired-effect columns: {sorted(missing)}")
    if primary_block_size_deg not in block_sizes_deg:
        raise ValueError("Primary block size must be included in block_sizes_deg")
    if bootstrap_reps < 100:
        raise ValueError("At least 100 bootstrap resamples are required")

    rng = np.random.default_rng(random_state)
    summaries: list[dict] = []
    sensitivity: list[dict] = []
    grouped = frame.groupby(group_columns, sort=True, dropna=False)
    for key, group in grouped:
        key = key if isinstance(key, tuple) else (key,)
        identity = dict(zip(group_columns, key))
        values = group[
            [tfdi_column, tvdi_column, longitude_column, latitude_column]
        ].apply(pd.to_numeric, errors="coerce")
        valid = np.isfinite(values).all(axis=1)
        values = values.loc[valid]
        values = values[
            values[tfdi_column].between(-1.0, 1.0)
            & values[tvdi_column].between(-1.0, 1.0)
        ]
        if len(values) < 3:
            continue

        tfdi = values[tfdi_column].to_numpy(dtype=float)
        tvdi = values[tvdi_column].to_numpy(dtype=float)
        delta = tfdi - tvdi
        longitude = values[longitude_column].to_numpy(dtype=float)
        latitude = values[latitude_column].to_numpy(dtype=float)
        block_rows = []
        for block_size in block_sizes_deg:
            row = _spatial_block_summary(
                delta,
                longitude,
                latitude,
                block_size,
                bootstrap_reps,
                rng,
            )
            row = {**identity, **row}
            block_rows.append(row)
            sensitivity.append(row)
        primary = next(
            row
            for row in block_rows
            if row["block_size_deg"] == primary_block_size_deg
        )
        q25, median, q75 = np.quantile(delta, [0.25, 0.5, 0.75])
        summaries.append(
            {
                **identity,
                "common_valid_n": int(len(delta)),
                "TFDI_mean_r": float(tfdi.mean()),
                "TVDI_mean_r": float(tvdi.mean()),
                "TFDI_median_r": float(np.median(tfdi)),
                "TVDI_median_r": float(np.median(tvdi)),
                "delta_r_definition": "r_TFDI_minus_r_TVDI",
                "delta_r_mean": float(delta.mean()),
                "delta_r_mean_spatial_block_CI025": primary[
                    "mean_delta_ci025"
                ],
                "delta_r_mean_spatial_block_CI975": primary[
                    "mean_delta_ci975"
                ],
                "delta_r_median": float(median),
                "delta_r_q25": float(q25),
                "delta_r_q75": float(q75),
                "delta_r_IQR": float(q75 - q25),
                "TFDI_stronger_negative_percent_delta_lt_0": float(
                    100.0 * np.mean(delta < 0)
                ),
                "primary_block_size_deg": float(primary_block_size_deg),
                "primary_n_blocks": int(primary["n_blocks"]),
            }
        )
    return PairedEffectResult(
        summary=pd.DataFrame(summaries),
        block_sensitivity=pd.DataFrame(sensitivity),
    )


def audit_edge_ordering(
    fits: pd.DataFrame,
    points: pd.DataFrame,
    group_columns: list[str],
    edge_column: str = "edge",
    vi_column: str = "vi",
    temperature_column: str = "lst",
) -> pd.DataFrame:
    """Check that selected dry edges remain above wet edges."""
    fit_columns = set(group_columns) | {
        "dry_slope",
        "dry_intercept",
        "wet_slope",
        "wet_intercept",
    }
    point_columns = set(group_columns) | {
        edge_column,
        vi_column,
        temperature_column,
    }
    if fit_columns.difference(fits.columns):
        raise ValueError("Selected-fit table lacks required edge coefficients")
    if point_columns.difference(points.columns):
        raise ValueError("Edge-point table lacks required columns")

    records: list[dict] = []
    for _, fit in fits.iterrows():
        selector = np.ones(len(points), dtype=bool)
        identity = {}
        for column in group_columns:
            identity[column] = fit[column]
            selector &= points[column].to_numpy() == fit[column]
        subset = points.loc[selector].copy()
        dry = subset[subset[edge_column].str.lower() == "dry"]
        wet = subset[subset[edge_column].str.lower() == "wet"]
        if dry.empty or wet.empty:
            raise ValueError(f"Missing dry or wet points for {identity}")

        shared_min = max(dry[vi_column].min(), wet[vi_column].min())
        shared_max = min(dry[vi_column].max(), wet[vi_column].max())
        if shared_max < shared_min:
            raise ValueError(f"Dry and wet edges have no shared VI domain: {identity}")
        gaps = []
        for vi in (shared_min, shared_max):
            dry_temperature = fit["dry_slope"] * vi + fit["dry_intercept"]
            wet_temperature = fit["wet_slope"] * vi + fit["wet_intercept"]
            gaps.append(float(dry_temperature - wet_temperature))

        dry_points = dry[[vi_column, temperature_column]].copy()
        wet_points = wet[[vi_column, temperature_column]].copy()
        dry_points["_vi_key"] = dry_points[vi_column].round(10)
        wet_points["_vi_key"] = wet_points[vi_column].round(10)
        common = dry_points.merge(wet_points, on="_vi_key", suffixes=("_dry", "_wet"))
        raw_gap = (
            common[f"{temperature_column}_dry"]
            - common[f"{temperature_column}_wet"]
        )
        records.append(
            {
                **identity,
                "shared_vi_min": float(shared_min),
                "shared_vi_max": float(shared_max),
                "common_percentile_bins": int(len(common)),
                "raw_percentile_min_gap_c": float(raw_gap.min()),
                "raw_percentile_median_gap_c": float(raw_gap.median()),
                "fitted_min_gap_shared_domain_c": float(min(gaps)),
                "raw_dry_above_wet_all_common_bins": bool((raw_gap >= 0).all()),
                "fitted_dry_above_wet_shared_domain": bool(min(gaps) > 0),
            }
        )
    return pd.DataFrame(records)
