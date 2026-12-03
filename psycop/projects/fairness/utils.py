from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, roc_auc_score


def na_auroc(
    y_true: pd.Series[float],
    y_pred: pd.Series[float],
    sample_weight: pd.Series[float] | None = None,
) -> float:
    if np.unique(y_true).size < 2:
        return np.nan

    return roc_auc_score(y_true, y_pred, sample_weight=sample_weight)  # type: ignore


def na_precision(
    y_true: pd.Series[float],
    y_pred: pd.Series[float],
    sample_weight: pd.Series[float] | None = None,
) -> float:
    return precision_score(
        y_true,
        y_pred,
        sample_weight=sample_weight,
        zero_division=np.nan,  # type: ignore
    )


def na_positive_metric(metric: Callable[..., float]) -> Callable[..., float]:
    def wrapper(
        y_true: pd.Series[float],
        y_pred: pd.Series[float],
        sample_weight: pd.Series[float] | None = None,
    ) -> float:
        if np.sum(np.asarray(y_true) == 1) == 0:
            return np.nan

        return metric(y_true, y_pred, sample_weight=sample_weight)

    return wrapper


def na_negative_metric(metric: Callable[..., float]) -> Callable[..., float]:
    def wrapper(
        y_true: pd.Series[float],
        y_pred: pd.Series[float],
        sample_weight: pd.Series[float] | None = None,
    ) -> float:
        if np.sum(np.asarray(y_true) == 0) == 0:
            return np.nan

        return metric(y_true, y_pred, sample_weight=sample_weight)

    return wrapper
