from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURES = [
    "return_1",
    "return_lag1",
    "return_lag2",
    "momentum_5",
    "momentum_20",
    "vol_10",
    "vol_20",
    "range",
    "volume_surprise",
    "intraday",
]


def design(bars: pd.DataFrame) -> pd.DataFrame:
    """The date index identifies the UTC day whose finalized close is observable."""
    log_close = np.log(bars.close)
    returns = log_close.diff()
    volume = np.log(bars.volume)
    rows = pd.DataFrame(index=bars.index)
    rows["return_1"] = returns
    rows["return_lag1"] = returns.shift(1)
    rows["return_lag2"] = returns.shift(2)
    rows["momentum_5"] = log_close.diff(5)
    rows["momentum_20"] = log_close.diff(20)
    rows["vol_10"] = returns.rolling(10).std()
    rows["vol_20"] = returns.rolling(20).std()
    rows["range"] = np.log(bars.high / bars.low)
    rows["volume_surprise"] = volume - volume.shift(1).rolling(20).mean()
    rows["intraday"] = np.log(bars.close / bars.open)
    sessions = bars.index.to_series()
    # Leave a complete session between a 24/7 market's close and the modeled fill.
    rows["entry"] = sessions.shift(-2)
    rows["exit"] = sessions.shift(-3)
    rows["target"] = bars.open.shift(-3) / bars.open.shift(-2) - 1
    complete = rows.iloc[20:-3].copy()
    if complete.empty or not np.isfinite(complete[[*FEATURES, "target"]]).all().all():
        raise ValueError("insufficient history or nonfinite feature/label")
    return complete


@dataclass(frozen=True)
class Fold:
    number: int
    train: pd.DataFrame
    test: pd.DataFrame


def folds(rows: pd.DataFrame, train_size: int, test_size: int):
    if train_size < 30 or test_size < 1:
        raise ValueError("train must be at least 30 and test positive")
    # Strict availability: a label settling on the first test date is excluded too.
    first = int(rows.index.searchsorted(rows.exit.iloc[min(train_size, len(rows)) - 1], side="right"))
    if first >= len(rows) or len(rows.loc[rows.exit < rows.index[first]]) < train_size:
        raise ValueError("insufficient observations for first purged fold")
    for number, start in enumerate(range(first, len(rows), test_size), 1):
        test = rows.iloc[start : start + test_size]
        train = rows.loc[rows.exit < test.index[0]].tail(train_size)
        if len(train) != train_size or train.exit.max() >= test.index.min():
            raise ValueError("label availability invariant violated")
        yield Fold(number, train, test)
