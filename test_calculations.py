# test_calculations.py
# Simple tests. Run with: pytest

import numpy as np
import pandas as pd

from calculations import clean_tickers, sharpe_ratio, shares_to_buy, tangency_weights


def fake_statistics():
    """Annual returns and covariance matrix for 4 made-up stocks."""
    mean_returns = pd.Series([0.30, 0.12, 0.08, 0.15], index=["A", "B", "C", "D"])
    volatility = np.array([0.30, 0.20, 0.15, 0.25])
    cov_matrix = pd.DataFrame(np.diag(volatility ** 2), index=mean_returns.index, columns=mean_returns.index)
    return mean_returns, cov_matrix


def test_weights_sum_to_one():
    mean_returns, cov_matrix = fake_statistics()
    weights, ok = tangency_weights(mean_returns, cov_matrix, 0.04, max_weight=1.0)
    assert ok
    assert abs(weights.sum() - 1) < 1e-6
    assert (weights >= 0).all()


def test_max_weight_is_respected():
    mean_returns, cov_matrix = fake_statistics()
    weights, ok = tangency_weights(mean_returns, cov_matrix, 0.04, max_weight=0.35)
    assert weights.max() <= 0.35 + 1e-6


def test_shares_are_rounded_down():
    weights = pd.Series([0.5, 0.5], index=["A", "B"])
    prices = pd.Series([30.0, 400.0], index=["A", "B"])
    table, cash_left = shares_to_buy(weights, prices, 1000)
    table = table.set_index("Ticker")
    assert table.loc["A", "Shares"] == 16   # floor(500 / 30) = 16
    assert table.loc["B", "Shares"] == 1    # floor(500 / 400) = 1
    assert abs(cash_left - (1000 - 16 * 30 - 400)) < 1e-9


def test_sharpe_ratio():
    mean_returns = pd.Series([0.10, 0.20])
    cov_matrix = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]])
    weights = np.array([0.5, 0.5])
    volatility = np.sqrt(0.25 * 0.04 + 0.25 * 0.09)
    assert abs(sharpe_ratio(weights, mean_returns, cov_matrix, 0.04) - (0.15 - 0.04) / volatility) < 1e-9


def test_clean_tickers():
    tickers, warnings = clean_tickers(["brk.b", "AAPL", "aapl", " "])
    assert tickers == ["BRK-B", "AAPL"]
    assert len(warnings) == 1
