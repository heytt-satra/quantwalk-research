from __future__ import annotations

import hashlib
import io
import os
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]
ARCHIVE = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1d"


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    """Enforce one final, unadjusted UTC bar per calendar day, for one instrument."""
    if list(frame.columns) != ["date", *COLUMNS]:
        raise ValueError("expected CSV header date,open,high,low,close,volume")
    index = pd.DatetimeIndex(pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise"), name="date")
    if len(index) < 2 or index.hasnans or not index.equals(pd.date_range(index[0], periods=len(index))):
        raise ValueError("dates must be consecutive, ordered, unique UTC calendar days")
    if index[-1] >= pd.Timestamp.now("UTC").tz_localize(None).normalize():
        raise ValueError("the last UTC session has not closed")
    bars = frame[COLUMNS].apply(pd.to_numeric, errors="raise").astype(float)
    bars.index = index
    if not np.isfinite(bars.values).all() or (bars.iloc[:, :4] <= 0).any().any():
        raise ValueError("OHLC must be positive and all observations finite")
    if (bars.high < bars[["open", "low", "close"]].max(axis=1)).any():
        raise ValueError("high below another price")
    if (bars.low > bars[["open", "close"]].min(axis=1)).any() or (bars.volume <= 0).any():
        raise ValueError("invalid low or nonpositive volume")
    return bars


def fixture(days: int = 900, seed: int = 17) -> pd.DataFrame:
    if days < 2:
        raise ValueError("at least two days required")
    rng = np.random.default_rng(seed)
    volatility = np.where(np.arange(days) // 100 % 2, 0.028, 0.012)
    opens = 100 * np.exp(np.r_[0, rng.normal(0, volatility[:-1]).cumsum()])
    close = np.r_[opens[1:], opens[-1] * np.exp(rng.normal(0, volatility[-1]))]
    spread = np.abs(rng.normal(0, 0.007, days))
    return pd.DataFrame(
        dict(
            date=pd.date_range("2019-01-01", periods=days).strftime("%Y-%m-%d"),
            open=opens,
            high=np.maximum(opens, close) * np.exp(spread),
            low=np.minimum(opens, close) * np.exp(-spread),
            close=close,
            volume=rng.lognormal(10, 0.4, days),
        )
    )


def fetch_month(month: pd.Period) -> tuple[pd.DataFrame, dict]:
    name = f"BTCUSDT-1d-{month}.zip"
    url = f"{ARCHIVE}/{name}"
    with urlopen(url + ".CHECKSUM", timeout=40) as response:
        expected = response.read().decode().split()[0]
    with urlopen(url, timeout=40) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError(f"checksum mismatch for {name}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open(name.replace(".zip", ".csv")) as source:
            rows = pd.read_csv(source, header=None)
    stamps = rows.iloc[:, 0]
    unit = "us" if stamps.iloc[0] >= 10**15 else "ms"
    dates = pd.DatetimeIndex(pd.to_datetime(stamps, unit=unit, utc=True))
    wanted = pd.date_range(month.start_time, periods=month.days_in_month, tz="UTC")
    if not dates.equals(wanted):
        raise ValueError(f"incomplete or misaligned archive for {month}")
    bars = rows.iloc[:, 1:6].copy()
    bars.columns = COLUMNS
    bars.insert(0, "date", dates.strftime("%Y-%m-%d"))
    return bars, {"url": url, "sha256": digest}


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    """Install a complete CSV even when a download is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        frame.to_csv(temp, index=False, lineterminator="\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
