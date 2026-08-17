from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass(frozen=True)
class PathModelResult:
    coefficients: pd.DataFrame
    total_effects: pd.DataFrame


def _standardize(frame: pd.DataFrame) -> pd.DataFrame:
    standard_deviation = frame.std(ddof=0)
    if (standard_deviation == 0).any():
        constant = standard_deviation[standard_deviation == 0].index.tolist()
        raise ValueError(f"Constant variables cannot enter the path model: {constant}")
    return (frame - frame.mean()) / standard_deviation


def _fit_equation(data: pd.DataFrame, outcome: str, predictors: list[str]) -> pd.DataFrame:
    model = sm.OLS(data[outcome], sm.add_constant(data[predictors])).fit()
    records = []
    for predictor in predictors:
        records.append(
            {
                "outcome": outcome,
                "predictor": predictor,
                "coefficient": float(model.params[predictor]),
                "standard_error": float(model.bse[predictor]),
                "p": float(model.pvalues[predictor]),
                "r_squared": float(model.rsquared),
                "n": int(model.nobs),
            }
        )
    return pd.DataFrame(records)


def fit_observed_variable_sem(
    frame: pd.DataFrame,
    drivers: list[str],
    lst_column: str = "LST",
    sif_column: str = "SIF",
    target_column: str = "TFDI",
) -> PathModelResult:
    columns = drivers + [lst_column, sif_column, target_column]
    data = _standardize(frame[columns].dropna())
    if len(data) <= len(columns) + 2:
        raise ValueError("Insufficient complete observations for the path model")

    lst_paths = _fit_equation(data, lst_column, drivers)
    sif_paths = _fit_equation(data, sif_column, drivers + [lst_column])
    target_paths = _fit_equation(data, target_column, drivers + [lst_column, sif_column])
    coefficients = pd.concat([lst_paths, sif_paths, target_paths], ignore_index=True)

    def coefficient(outcome: str, predictor: str) -> float:
        selected = coefficients[
            (coefficients["outcome"] == outcome) & (coefficients["predictor"] == predictor)
        ]
        return float(selected.iloc[0]["coefficient"])

    lst_to_sif = coefficient(sif_column, lst_column)
    lst_to_target = coefficient(target_column, lst_column)
    sif_to_target = coefficient(target_column, sif_column)
    effects = []
    for driver in drivers:
        direct = coefficient(target_column, driver)
        via_lst = coefficient(lst_column, driver) * lst_to_target
        via_sif = coefficient(sif_column, driver) * sif_to_target
        via_lst_sif = coefficient(lst_column, driver) * lst_to_sif * sif_to_target
        indirect = via_lst + via_sif + via_lst_sif
        effects.append(
            {
                "driver": driver,
                "direct_effect": direct,
                "indirect_via_lst": via_lst,
                "indirect_via_sif": via_sif,
                "indirect_via_lst_and_sif": via_lst_sif,
                "indirect_effect": indirect,
                "total_effect": direct + indirect,
            }
        )
    return PathModelResult(coefficients=coefficients, total_effects=pd.DataFrame(effects))
