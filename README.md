# Beginner Portfolio Builder

A Streamlit app for beginner investors. You enter the stocks you want to invest in and the amount.
The app:
- downloads 2 years of prices from Yahoo Finance;
- finds the **tangency portfolio** (highest Sharpe ratio) with `scipy.optimize.minimize`
  (weights add up to 100%, no short selling, max weight per stock);
- compares it with the **minimum volatility** and **equal weight (1/N)** portfolios;
- tells you how many whole shares to buy and how much cash is left;
- shows risk metrics (return, volatility, Sharpe, beta vs SPY, max drawdown, VaR 95%, top-3 share)
  with simple explanations and warnings;
- rebalances a saved portfolio later (upload the Excel report again);
- exports an Excel report (sheets Portfolio, Comparison, Risk, Correlation).

## Files
- `calculations.py` – all calculations
- `report.py` – Excel export
- `app.py` – Streamlit interface
- `test_calculations.py` – tests
- `data/my_stocks.xlsx` – sample list of 10 stocks

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
Run tests: `pytest`

## How to use
1. **Step 1 (main page):** upload an Excel file with a `Ticker` column (one ticker per row),
   or type tickers separated by commas. An uploaded file has priority. Click "Download example file"
   to get a template (`data/my_stocks.xlsx`).
2. **Step 2 (sidebar):** set the amount to invest, the risk-free rate and the max weight of one stock.
3. Look at the tabs **My Portfolio, Comparison, Risk, Rebalance** and download the Excel report.

## Deploy on Streamlit Community Cloud
1. Upload the project (with the `data` folder) to a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "Create app", choose the repository and set the main file to `app.py`.
4. Click "Deploy".

*This is a student project, not investment advice. Past returns do not guarantee future results.*
