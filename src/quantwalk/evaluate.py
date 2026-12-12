from __future__ import annotations

import numpy as np
import pandas as pd

from .models import MODELS


def portfolio(rows, weights, bps):
    """Self-financing long/cash account in units of initial NAV, fractional holdings."""
    rate = bps / 10_000
    nav, risky = 1.0, 0.0
    ledger = []
    for i, ((date, row), weight) in enumerate(zip(rows.iterrows(), weights, strict=True)):
        # Solve new risky dollars = weight * (NAV - fee * abs(trade)).
        side = np.sign(weight * nav - risky)
        order = (weight * nav - risky) / (1 + weight * rate * side)
        traded = abs(order)
        pnl = (risky + order) * row.target
        risky = (risky + order) * (1 + row.target)
        if i == len(rows) - 1:
            traded += risky  # close remaining inventory at final exit
        fees = traded * rate
        end = nav + pnl - fees
        ledger.append(
            dict(
                date=date,
                entry=row.entry,
                exit=row.exit,
                fold=row.fold,
                weight=weight,
                open_nav=nav,
                gross_pnl=pnl,
                traded=traded,
                turnover=traded / nav,
                cost=fees,
                net_return=end / nav - 1,
                nav=end,
            )
        )
        nav = end
    return pd.DataFrame(ledger)


def performance(frame):
    growth = frame.nav.iloc[-1] / frame.open_nav.iloc[0]
    equity = np.r_[frame.open_nav.iloc[0], frame.nav.to_numpy()]
    drawdown = equity / np.maximum.accumulate(equity) - 1
    returns = frame.net_return
    sd = returns.std()
    return dict(
        days=len(frame),
        net_return=growth - 1,
        max_drawdown=drawdown.min(),
        annual_vol=sd * np.sqrt(365) if len(frame) > 1 else np.nan,
        sharpe=returns.mean() / sd * np.sqrt(365) if sd > 0 else np.nan,
        mean_daily_turnover=frame.turnover.mean(),
        cost_initial_nav=frame.cost.sum(),
        mean_weight=frame.weight.mean(),
    )


def forecast_scores(frame, name, seed):
    y, pred = frame.target.to_numpy(), frame[name].to_numpy(dtype=float)
    error = pred - y
    improvement = y * y - error * error
    # Paired circular moving-block bootstrap protects short-range dependence.
    rng = np.random.default_rng(seed)
    n = len(y)
    block = min(10, n)
    starts = rng.integers(0, n, (500, int(np.ceil(n / block))))
    idx = ((starts[..., None] + np.arange(block)) % n).reshape(500, -1)[:, :n]
    lo, hi = np.quantile(improvement[idx].mean(axis=1), [0.025, 0.975])
    ranks = frame[name].rank()
    return dict(
        n=n,
        mae=np.abs(error).mean(),
        rmse=np.sqrt((error**2).mean()),
        rank_ic=ranks.corr(frame.target.rank())
        if ranks.nunique() > 1 and frame.target.nunique() > 1
        else np.nan,
        mse_gain_vs_zero=improvement.mean(),
        mse_gain_lo95=lo,
        mse_gain_hi95=hi,
    )


def evaluate(rows, costs, annual_risk, hurdle_bps, seed):
    reports, scores, ledgers = [], [], []
    risk_weight = np.minimum(1.0, annual_risk / (np.sqrt(365) * rows.vol_20.clip(lower=1e-8)))
    for name in MODELS:
        for period, group in [("all", rows), *rows.groupby("fold")]:
            scores.append(dict(model=name, period=period, **forecast_scores(group, name, seed)))
    for name in (*MODELS, "buy_hold"):
        weights = (
            np.ones(len(rows))
            if name == "buy_hold"
            else risk_weight * (rows[name] > hurdle_bps / 10_000)
        )
        for bps in costs:
            account = portfolio(rows, weights, bps)
            account["model"], account["bps"] = name, bps
            ledgers.append(account)
            for period, group in [("all", account), *account.groupby("fold")]:
                reports.append(dict(model=name, bps=bps, period=period, **performance(group)))
    return pd.DataFrame(scores), pd.DataFrame(reports), pd.concat(ledgers, ignore_index=True)
