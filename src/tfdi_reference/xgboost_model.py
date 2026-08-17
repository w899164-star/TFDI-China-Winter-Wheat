from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


@dataclass(frozen=True)
class XGBoostResult:
    model: Pipeline
    best_parameters: dict[str, object]
    cross_validation_score: float
    importance: pd.DataFrame
    selected_features: list[str]


DEFAULT_SEARCH_SPACE = {
    "model__n_estimators": [200, 400, 600, 800],
    "model__max_depth": [2, 3, 4, 5, 6],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 10],
}


def fit_xgboost_attribution(
    frame: pd.DataFrame,
    predictors: list[str],
    target: str,
    random_state: int = 42,
    search_iterations: int = 40,
    cumulative_importance: float = 0.90,
) -> XGBoostResult:
    data = frame[predictors + [target]].dropna()
    if len(data) < 20:
        raise ValueError("At least 20 complete observations are required")

    x = data[predictors]
    y = data[target]
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )
    cross_validation = KFold(n_splits=5, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        pipeline,
        DEFAULT_SEARCH_SPACE,
        n_iter=search_iterations,
        scoring="r2",
        cv=cross_validation,
        random_state=random_state,
        n_jobs=-1,
        refit=True,
    )
    search.fit(x, y)

    permutation = permutation_importance(
        search.best_estimator_,
        x,
        y,
        scoring="r2",
        n_repeats=20,
        random_state=random_state,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": predictors,
            "importance_mean": permutation.importances_mean,
            "importance_sd": permutation.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, ignore_index=True)
    positive = importance["importance_mean"].clip(lower=0)
    denominator = positive.sum()
    importance["relative_importance"] = positive / denominator if denominator > 0 else 0.0
    importance["cumulative_importance"] = importance["relative_importance"].cumsum()
    cutoff = int(np.searchsorted(importance["cumulative_importance"], cumulative_importance)) + 1
    selected = importance.loc[: max(0, cutoff - 1), "feature"].tolist()

    return XGBoostResult(
        model=search.best_estimator_,
        best_parameters=search.best_params_,
        cross_validation_score=float(search.best_score_),
        importance=importance,
        selected_features=selected,
    )
