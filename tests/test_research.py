import numpy as np
import pandas as pd
import pytest

from quantwalk.data import fixture, validate
from quantwalk.evaluate import performance, portfolio
from quantwalk.models import MODELS, forecast
from quantwalk.research import FEATURES, Fold, design, folds


@pytest.mark.parametrize(
    "issue", ["duplicate", "gap", "descending", "bad_high", "zero", "nan", "infinity"]
)
def test_reject_bad_bars(issue):
    data = fixture(90)
    if issue == "duplicate":
        data.loc[1, "date"] = data.date[0]
    elif issue == "gap":
        data = data.drop(22)
    elif issue == "descending":
        data = data.iloc[::-1]
    elif issue == "bad_high":
        data.loc[8, "high"] = 1
    elif issue == "zero":
        data.loc[8, "volume"] = 0
    elif issue == "nan":
        data.loc[8, "close"] = np.nan
    else:
        data.loc[8, "open"] = np.inf
    with pytest.raises(ValueError):
        validate(data)


def test_features_invariant_under_future_shock_and_label_matches_fills():
    bars = validate(fixture())
    cutoff = bars.index[480]
    changed = bars.copy()
    changed.loc[changed.index > cutoff] *= 2
    original, shocked = design(bars), design(changed)
    pd.testing.assert_frame_equal(original.loc[:cutoff, FEATURES], shocked.loc[:cutoff, FEATURES])
    row = original.loc[cutoff]
    assert (row.entry, row.exit) == (bars.index[482], bars.index[483])
    np.testing.assert_allclose(row.target, bars.open.iloc[483] / bars.open.iloc[482] - 1)


def test_purge_partial_tail_and_exactly_once_coverage():
    rows = design(validate(fixture(183)))
    schedule = list(folds(rows, 60, 16))
    assert len(schedule[-1].test) < 16
    for fold in schedule:
        assert len(fold.train) == 60
        assert fold.train.exit.max() < fold.test.index[0]
    joined = pd.concat([f.test for f in schedule])
    pd.testing.assert_frame_equal(joined, rows.loc[schedule[0].test.index[0] :])


def test_test_labels_and_later_features_cannot_change_first_forecast():
    rows = design(validate(fixture(140)))
    fold = next(folds(rows, 60, 20))
    first, audit = forecast(fold, 17)
    changed = fold.test.copy()
    changed["target"] = 0.99
    changed.loc[changed.index[1:], FEATURES] = 9999
    second, audit2 = forecast(Fold(1, fold.train, changed), 17)
    np.testing.assert_allclose(
        first.iloc[0][list(MODELS)].astype(float),
        second.iloc[0][list(MODELS)].astype(float),
        rtol=0,
        atol=0,
    )
    assert audit == audit2
    np.testing.assert_allclose(audit["feature_mean"], fold.train[FEATURES].mean())


def test_buy_hold_pays_only_entry_and_exit_and_includes_first_loss():
    rows = design(validate(fixture())).iloc[:2].copy()
    rows["target"], rows["fold"] = [-0.1, 0.2], [1, 2]
    account = portfolio(rows, [1, 1], 100)
    np.testing.assert_allclose(account.nav.iloc[-1], (1 / 1.01) * 0.9 * 1.2 * 0.99)
    np.testing.assert_allclose(account.cost, account.traded * 0.01)
    np.testing.assert_allclose(account.nav, account.open_nav + account.gross_pnl - account.cost)
    assert performance(account)["max_drawdown"] == pytest.approx(0.9 / 1.01 - 1)
    assert account.open_nav.iloc[1] == account.nav.iloc[0]


def test_fractional_weight_rebalances_drift_and_cash_stays_flat():
    rows = design(validate(fixture())).iloc[:3].assign(target=[0.2, -0.1, 0.0], fold=1)
    ledger = portfolio(rows, [0.5] * 3, 0)
    assert ledger.traded.iloc[1] == pytest.approx(0.05)
    np.testing.assert_allclose(portfolio(rows, [0] * 3, 25).nav, 1)


def test_short_history_fails():
    with pytest.raises(ValueError):
        list(folds(design(validate(fixture(90))), 70, 10))
