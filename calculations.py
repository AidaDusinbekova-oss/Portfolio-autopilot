# calculations.py
# All calculations: tickers, prices, statistics, optimization, shares, risk and rebalancing.

import logging
from statistics import NormalDist

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

TRADING_DAYS = 252
MIN_HISTORY_DAYS = 252  # 1 year of trading days
BENCHMARK = "SPY"

logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # hide yfinance error messages, we show our own

# Plain-language explanations for beginners
METRIC_HELP = {
    "Expected Return": "Average yearly return of this mix of stocks over the last 2 years. It is not a promise for the future.",
    "Volatility": "How much the portfolio value goes up and down during a year. Higher number = bumpier ride.",
    "Sharpe Ratio": "Extra return (above the risk-free rate) you got for each unit of risk. Above 1 is usually good.",
    "Beta vs SPY": "How strongly the portfolio follows the US market. 1 = moves like SPY, above 1 = moves more than the market.",
    "Max Drawdown": "The biggest fall from a peak to a bottom in the past. This is the worst loss you would have seen on paper.",
    "VaR 95% Historical (1 day)": "On 95% of past days the daily loss was smaller than this number.",
    "VaR 95% Parametric (1 day)": "The same idea as above, but calculated with the normal distribution formula.",
    "Top-3 Share": "Part of your money that sits in the 3 biggest positions. A high number means less diversification.",
}


# ---------------- 1. Tickers ----------------

def clean_tickers(tickers):
    """Make tickers upper case, replace '.' with '-' (BRK.B -> BRK-B), remove empty values and duplicates."""
    clean = []
    warnings = []
    for ticker in tickers:
        ticker = str(ticker).strip().upper().replace(".", "-")
        if ticker == "" or ticker == "NAN":
            continue
        if ticker in clean:
            warnings.append(f"{ticker} was entered more than once, the duplicate was removed.")
        else:
            clean.append(ticker)
    return clean, warnings


def tickers_from_text(text):
    """Split text like 'AAPL, MSFT, KO' into a list of tickers."""
    return text.replace("\n", ",").replace(";", ",").split(",")


def tickers_from_excel(file):
    """Read the 'Ticker' column from an Excel file."""
    df = pd.read_excel(file)
    df.columns = [str(col).strip() for col in df.columns]
    if "Ticker" not in df.columns:
        raise ValueError("The Excel file must have a column called 'Ticker'.")
    return df["Ticker"].dropna().tolist()


# ---------------- 2. Prices ----------------

def download_prices(tickers, period="2y"):
    """Download daily close prices for all tickers in one request (adjusted for splits and dividends)."""
    try:
        data = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    except Exception as error:
        print("Download failed:", error)
        return pd.DataFrame()
    if data is None or data.empty:
        return pd.DataFrame()

    prices = data["Close"]
    if isinstance(prices, pd.Series):  # happens when only one ticker is downloaded
        prices = prices.to_frame(tickers[0])
    return prices.dropna(axis=1, how="all")  # tickers that did not load are skipped


def check_history(tickers, prices, min_days=MIN_HISTORY_DAYS):
    """Keep only tickers that loaded and have at least 1 year (252 days) of prices."""
    good = []
    warnings = []
    for ticker in tickers:
        if ticker not in prices.columns:
            warnings.append(f"{ticker}: no data from Yahoo Finance, removed.")
        elif prices[ticker].count() < min_days:
            warnings.append(f"{ticker}: only {prices[ticker].count()} days of history (less than 1 year), removed.")
        else:
            good.append(ticker)
    return good, warnings


def last_prices(prices):
    """Latest available price of every ticker."""
    return prices.ffill().iloc[-1]


# ---------------- 3. Statistics ----------------

def annual_statistics(returns):
    """Annual return = mean * 252, volatility = std * sqrt(252), covariance = cov * 252."""
    mean_returns = returns.mean() * TRADING_DAYS
    volatility = returns.std() * np.sqrt(TRADING_DAYS)
    cov_matrix = returns.cov() * TRADING_DAYS
    corr_matrix = returns.corr()
    return mean_returns, volatility, cov_matrix, corr_matrix


def portfolio_return(weights, mean_returns):
    """Portfolio return = sum(w * r)."""
    return float(np.dot(weights, mean_returns))


def portfolio_volatility(weights, cov_matrix):
    """Portfolio volatility = sqrt(w' * Cov * w)."""
    return float(np.sqrt(np.dot(weights, np.dot(cov_matrix, weights))))


def sharpe_ratio(weights, mean_returns, cov_matrix, risk_free=0.04):
    """Sharpe = (portfolio return - risk-free rate) / portfolio volatility."""
    return (portfolio_return(weights, mean_returns) - risk_free) / portfolio_volatility(weights, cov_matrix)


# ---------------- 4-5. Optimization ----------------

def optimize_weights(objective, n, max_weight, extra_constraints=None):
    """Minimize the objective with sum(w) = 1 and 0 <= w <= max_weight (SLSQP method)."""
    start = np.ones(n) / n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    if extra_constraints:
        constraints = constraints + extra_constraints
    bounds = [(0, max_weight)] * n
    result = minimize(objective, start, method="SLSQP", bounds=bounds, constraints=constraints)
    weights = np.maximum(result.x, 0)  # remove tiny negative numbers like -1e-17
    return weights / weights.sum(), result.success


def tangency_weights(mean_returns, cov_matrix, risk_free, max_weight):
    """Tangency portfolio = weights with the highest Sharpe ratio (we minimize -Sharpe)."""
    def negative_sharpe(w):
        return -sharpe_ratio(w, mean_returns, cov_matrix, risk_free)
    return optimize_weights(negative_sharpe, len(mean_returns), max_weight)


def min_volatility_weights(cov_matrix, max_weight):
    """Minimum volatility portfolio = weights with the lowest sqrt(w' * Cov * w)."""
    def volatility(w):
        return portfolio_volatility(w, cov_matrix)
    return optimize_weights(volatility, len(cov_matrix), max_weight)


def find_portfolios(mean_returns, cov_matrix, risk_free, max_weight):
    """Weights of the three portfolios: tangency, minimum volatility and equal weight (1/N)."""
    tickers = mean_returns.index
    warnings = []
    tangency, ok1 = tangency_weights(mean_returns, cov_matrix, risk_free, max_weight)
    min_vol, ok2 = min_volatility_weights(cov_matrix, max_weight)
    if not (ok1 and ok2):
        warnings.append("The optimizer did not fully converge, results may be approximate.")
    portfolios = {
        "Tangency (Max Sharpe)": pd.Series(tangency, index=tickers),
        "Minimum Volatility": pd.Series(min_vol, index=tickers),
        "Equal Weight (1/N)": pd.Series(1 / len(tickers), index=tickers),
    }
    return portfolios, warnings


def efficient_frontier(mean_returns, cov_matrix, max_weight, points=25):
    """For each target return find the lowest volatility: min sqrt(w'Cov w) with sum(w * r) = target."""
    n = len(mean_returns)
    low_w, _ = min_volatility_weights(cov_matrix, max_weight)
    high_w, _ = optimize_weights(lambda w: -portfolio_return(w, mean_returns), n, max_weight)
    low = portfolio_return(low_w, mean_returns)
    high = portfolio_return(high_w, mean_returns)

    rows = []
    for target in np.linspace(low, high, points):
        # t=target saves the current target inside the lambda
        same_return = [{"type": "eq", "fun": lambda w, t=target: portfolio_return(w, mean_returns) - t}]
        w, ok = optimize_weights(lambda w: portfolio_volatility(w, cov_matrix), n, max_weight, same_return)
        if ok:
            rows.append({"Volatility": portfolio_volatility(w, cov_matrix), "Return": target})
    return pd.DataFrame(rows)


# ---------------- 6. Shares to buy ----------------

def shares_to_buy(weights, prices_now, amount):
    """Shares = floor(weight * amount / price), cost = shares * price, cash left = amount - total cost."""
    table = pd.DataFrame({
        "Ticker": weights.index,
        "Target Weight": weights.values,
        "Price ($)": prices_now[weights.index].values,
    })
    table["Shares"] = np.floor(table["Target Weight"] * amount / table["Price ($)"]).astype(int)
    table["Cost ($)"] = table["Shares"] * table["Price ($)"]
    table["Final Weight"] = table["Cost ($)"] / amount
    cash_left = amount - table["Cost ($)"].sum()
    table = table.sort_values("Target Weight", ascending=False).reset_index(drop=True)
    return table, cash_left


# ---------------- 7. Risk ----------------

def daily_portfolio_returns(returns, weights):
    """Daily portfolio return = sum(w * daily stock return)."""
    return returns[weights.index].dot(weights.values)


def beta(returns, market_returns):
    """Beta = Cov(stock, market) / Var(market)."""
    both = pd.concat([returns, market_returns], axis=1).dropna()
    return both.iloc[:, 0].cov(both.iloc[:, 1]) / both.iloc[:, 1].var()


def max_drawdown(returns):
    """Max drawdown = min(value / highest value so far - 1)."""
    value = (1 + returns).cumprod()
    return (value / value.cummax() - 1).min()


def var_historical(returns, confidence=0.95):
    """Historical VaR = -(5th percentile of daily returns)."""
    return -np.percentile(returns, (1 - confidence) * 100)


def var_parametric(returns, confidence=0.95):
    """Parametric VaR = -(mean + z * std), z = -1.645 for 95%."""
    z = NormalDist().inv_cdf(1 - confidence)
    return -(returns.mean() + z * returns.std())


def risk_metrics(daily_returns, market_returns, weights, risk_free=0.04):
    """All risk numbers for one portfolio."""
    annual_ret = daily_returns.mean() * TRADING_DAYS
    annual_vol = daily_returns.std() * np.sqrt(TRADING_DAYS)
    return {
        "Expected Return": annual_ret,
        "Volatility": annual_vol,
        "Sharpe Ratio": (annual_ret - risk_free) / annual_vol,
        "Beta vs SPY": beta(daily_returns, market_returns) if market_returns is not None else np.nan,
        "Max Drawdown": max_drawdown(daily_returns),
        "VaR 95% Historical (1 day)": var_historical(daily_returns),
        "VaR 95% Parametric (1 day)": var_parametric(daily_returns),
        "Top-3 Share": weights.sort_values(ascending=False).head(3).sum(),
    }


def compare_portfolios(portfolios, returns, market_returns, risk_free):
    """Table with return, volatility, Sharpe, beta and max drawdown of every portfolio."""
    rows = []
    for name, weights in portfolios.items():
        metrics = risk_metrics(daily_portfolio_returns(returns, weights), market_returns, weights, risk_free)
        metrics["Portfolio"] = name
        rows.append(metrics)
    table = pd.DataFrame(rows)
    columns = ["Portfolio", "Expected Return", "Volatility", "Sharpe Ratio", "Beta vs SPY", "Max Drawdown"]
    return table[columns]


def growth_of_money(portfolios, returns, market_returns, amount):
    """Value over time = amount * cumulative product of (1 + daily return)."""
    growth = pd.DataFrame(index=returns.index)
    for name, weights in portfolios.items():
        growth[name] = amount * (1 + daily_portfolio_returns(returns, weights)).cumprod()
    if market_returns is not None:
        growth[BENCHMARK] = amount * (1 + market_returns.fillna(0)).cumprod()
    return growth


# ---------------- 9. Warnings for beginners ----------------

def beginner_warnings(weights, stock_volatility, stock_betas, corr_matrix, metrics):
    """Simple warnings: weight > 30%, beta > 1.2, correlation > 0.8, high volatility."""
    warnings = []
    for ticker, weight in weights.items():
        if weight > 0.30:
            warnings.append(f"{ticker} is {weight:.1%} of the portfolio. If it falls, your whole portfolio suffers a lot.")
        if weight > 0.01 and stock_betas[ticker] > 1.2:
            warnings.append(f"{ticker} has beta {stock_betas[ticker]:.2f}: it usually moves more than the market.")
        if weight > 0.01 and stock_volatility[ticker] > 0.40:
            warnings.append(f"{ticker} is very volatile ({stock_volatility[ticker]:.0%} per year).")

    tickers = list(corr_matrix.columns)
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            if corr_matrix.iloc[i, j] > 0.8:
                warnings.append(f"{tickers[i]} and {tickers[j]} move almost together (correlation "
                                f"{corr_matrix.iloc[i, j]:.2f}), so they do not diversify each other.")
    if metrics["Volatility"] > 0.25:
        warnings.append(f"Portfolio volatility is high ({metrics['Volatility']:.0%} per year).")
    if metrics["Beta vs SPY"] > 1.2:
        warnings.append(f"Portfolio beta is {metrics['Beta vs SPY']:.2f}: it moves more than the market.")
    return warnings


# ---------------- Main function ----------------

def build_portfolio(tickers, amount=10000, risk_free=0.04, max_weight=0.35, prices=None):
    """Run all steps: check tickers, prices, statistics, optimization, shares and risk."""
    tickers, warnings = clean_tickers(tickers)
    if len(tickers) < 3:
        raise ValueError("Please enter at least 3 different tickers.")
    if prices is None:
        prices = download_prices(tickers + [BENCHMARK])
    if prices.empty:
        raise ValueError("Yahoo Finance did not return any data. Check the tickers and your internet connection.")

    tickers, history_warnings = check_history(tickers, prices)
    warnings += history_warnings
    if len(tickers) < 3:
        raise ValueError("Less than 3 stocks have enough price history. Please add more tickers.")
    if max_weight * len(tickers) < 1:
        max_weight = 1 / len(tickers)
        warnings.append(f"Max weight was too small for {len(tickers)} stocks, it was set to {max_weight:.0%}.")

    returns = prices[tickers].pct_change().dropna()
    market_returns = prices[BENCHMARK].pct_change().reindex(returns.index) if BENCHMARK in prices.columns else None
    mean_returns, stock_volatility, cov_matrix, corr_matrix = annual_statistics(returns)

    portfolios, optimizer_warnings = find_portfolios(mean_returns, cov_matrix, risk_free, max_weight)
    warnings += optimizer_warnings
    best = portfolios["Tangency (Max Sharpe)"]
    shares_table, cash_left = shares_to_buy(best, last_prices(prices), amount)

    metrics = risk_metrics(daily_portfolio_returns(returns, best), market_returns, best, risk_free)
    stock_betas = {t: beta(returns[t], market_returns) if market_returns is not None else np.nan for t in tickers}
    stock_table = pd.DataFrame({"Annual Return": mean_returns, "Volatility": stock_volatility,
                                "Beta vs SPY": pd.Series(stock_betas)})

    return {
        "tickers": tickers, "warnings": warnings, "amount": amount, "max_weight": max_weight,
        "portfolios": portfolios, "shares": shares_table, "cash_left": cash_left,
        "metrics": metrics, "stocks": stock_table, "correlation": corr_matrix, "covariance": cov_matrix,
        "comparison": compare_portfolios(portfolios, returns, market_returns, risk_free),
        "frontier": efficient_frontier(mean_returns, cov_matrix, max_weight),
        "growth": growth_of_money(portfolios, returns, market_returns, amount),
        "tips": beginner_warnings(best, stock_volatility, stock_betas, corr_matrix, metrics),
    }


# ---------------- 8. Rebalancing ----------------

def read_saved_portfolio(file):
    """Read sheet 'Portfolio' from a saved report: columns Ticker, Shares, Target Weight."""
    df = pd.read_excel(file, sheet_name="Portfolio")
    needed = ["Ticker", "Shares", "Target Weight"]
    missing = [col for col in needed if col not in df.columns]
    if missing:
        raise ValueError("The saved portfolio needs these columns: " + ", ".join(missing))
    df = df[needed].dropna(subset=["Ticker"])
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    df["Target Weight"] = df["Target Weight"] / df["Target Weight"].sum()  # make sure targets add up to 100%
    return df


def rebalance_plan(saved, prices_now, threshold=0.05):
    """Drift = current weight - target weight; trade if |drift| > threshold; shares = (target value - value) / price."""
    df = saved[saved["Ticker"].isin(prices_now.index)].copy()
    df["Price ($)"] = df["Ticker"].map(prices_now)
    df["Value ($)"] = df["Shares"] * df["Price ($)"]
    total_value = df["Value ($)"].sum()
    df["Current Weight"] = df["Value ($)"] / total_value
    df["Drift"] = df["Current Weight"] - df["Target Weight"]

    need_trade = df["Drift"].abs() > threshold
    shares = (df["Target Weight"] * total_value - df["Value ($)"]) / df["Price ($)"]
    df["Shares to Trade"] = np.where(need_trade, np.trunc(shares), 0).astype(int)
    df["Trade Value ($)"] = df["Shares to Trade"] * df["Price ($)"]
    df["Action"] = "HOLD"
    df.loc[df["Shares to Trade"] > 0, "Action"] = "BUY"
    df.loc[df["Shares to Trade"] < 0, "Action"] = "SELL"
    return df.reset_index(drop=True)
