# app.py
# Streamlit interface. Run with: streamlit run app.py

import os

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from calculations import (BENCHMARK, METRIC_HELP, build_portfolio, clean_tickers, download_prices,
                          last_prices, read_saved_portfolio, rebalance_plan, tickers_from_excel,
                          tickers_from_text)
from report import make_excel_report

SAMPLE_FILE = os.path.join(os.path.dirname(__file__), "data", "my_stocks.xlsx")
DEFAULT_TICKERS = "AAPL, MSFT, NVDA, JPM, BRK.B, JNJ, XOM, PG, HD, NEE"
COLORS = {"Tangency (Max Sharpe)": "#2a78d6", "Minimum Volatility": "#eb6834",
          "Equal Weight (1/N)": "#1baf7a", BENCHMARK: "#898781"}

EXCEL_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

st.set_page_config(page_title="Beginner Portfolio Builder", layout="wide")
st.title("Beginner Portfolio Builder")
st.write("Choose the stocks you like and the amount to invest. The app finds the mix with the best "
         "return for its risk (tangency portfolio) and tells you how many shares to buy.")


@st.cache_data(ttl=3600)
def get_prices(tickers, period):
    """Download prices once and keep them for one hour."""
    return download_prices(list(tickers), period)


# ---------------- Step 1: stocks (main page, always visible) ----------------
st.subheader("Step 1. Choose your stocks")
col1, col2 = st.columns(2)
uploaded = col1.file_uploader("Upload an Excel file with a 'Ticker' column", type=["xlsx"])
with open(SAMPLE_FILE, "rb") as sample:
    col1.download_button("Download example file", sample.read(), file_name="my_stocks.xlsx", mime=EXCEL_MIME)
text = col2.text_area("...or type tickers separated by commas (used when no file is uploaded)",
                      DEFAULT_TICKERS, height=120)

# an uploaded file has priority over the typed tickers
if uploaded is not None:
    try:
        raw_tickers = tickers_from_excel(uploaded)
    except Exception as error:
        st.error(f"Could not read the file: {error}")
        st.stop()
    st.success(f"Using your file **{uploaded.name}**: {len(raw_tickers)} tickers found.")
else:
    raw_tickers = tickers_from_text(text)
    st.info("No file uploaded yet, so the typed tickers are used.")

# ---------------- Sidebar: Step 2 ----------------
st.sidebar.header("Step 2. Settings")
amount = st.sidebar.number_input("Amount to invest ($)", min_value=100.0, value=10000.0, step=500.0)
risk_free = st.sidebar.number_input("Risk-free rate (%)", 0.0, 20.0, 4.0, 0.25) / 100
max_weight = st.sidebar.slider("Max weight of one stock (%)", 10, 100, 35, 5) / 100

# ---------------- Calculations ----------------
tickers, input_warnings = clean_tickers(raw_tickers)
with st.spinner("Downloading prices and building the portfolio..."):
    prices = get_prices(tuple(tickers + [BENCHMARK]), "2y")
    try:
        results = build_portfolio(tickers, amount, risk_free, max_weight, prices=prices)
    except ValueError as error:
        st.error(str(error))
        st.stop()

for message in input_warnings + results["warnings"]:
    st.warning(message)

st.sidebar.download_button("Download Excel report", make_excel_report(results), file_name="my_portfolio.xlsx",
                           mime=EXCEL_MIME)

metrics = results["metrics"]
tab1, tab2, tab3, tab4 = st.tabs(["My Portfolio", "Comparison", "Risk", "Rebalance"])

# ---------------- My Portfolio ----------------
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Expected Return", f"{metrics['Expected Return']:.1%}", help=METRIC_HELP["Expected Return"])
    col2.metric("Volatility", f"{metrics['Volatility']:.1%}", help=METRIC_HELP["Volatility"])
    col3.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']:.2f}", help=METRIC_HELP["Sharpe Ratio"])
    col4.metric("Cash Left", f"${results['cash_left']:,.2f}", help="Shares are bought in whole numbers, so some money is left.")

    shares = results["shares"]
    left, right = st.columns([2, 3])
    with left:
        pie_data = shares[shares["Target Weight"] > 0.005]
        fig = px.pie(pie_data, names="Ticker", values="Target Weight", title="Tangency Portfolio Weights", hole=0.3)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("What to buy")
        st.dataframe(shares[shares["Shares"] > 0], hide_index=True, width="stretch",
                     column_config={"Target Weight": st.column_config.NumberColumn(format="percent"),
                                    "Final Weight": st.column_config.NumberColumn(format="percent"),
                                    "Price ($)": st.column_config.NumberColumn(format="dollar"),
                                    "Cost ($)": st.column_config.NumberColumn(format="dollar")})
        # "\$" is needed because Streamlit reads $...$ as a math formula
        st.write(f"Total invested: **\\${amount - results['cash_left']:,.2f}**, cash left: "
                 f"**\\${results['cash_left']:,.2f}**.")
        skipped = shares[(shares["Target Weight"] > 0.005) & (shares["Shares"] == 0)]
        if len(skipped):
            st.info("Not enough money for one share of: " + ", ".join(skipped["Ticker"]) +
                    ". Increase the amount to buy them.")

# ---------------- Comparison ----------------
with tab2:
    st.write("The tangency portfolio is compared with two simple alternatives: the safest mix "
             "(minimum volatility) and putting the same amount in every stock (1/N).")
    st.dataframe(results["comparison"], hide_index=True, width="stretch",
                 column_config={name: st.column_config.NumberColumn(format="percent")
                                for name in ["Expected Return", "Volatility", "Max Drawdown"]})

    fig = go.Figure()
    frontier = results["frontier"]
    fig.add_scatter(x=frontier["Volatility"], y=frontier["Return"], mode="lines", name="Efficient frontier",
                    line=dict(color="#52514e", width=2))
    for _, row in results["comparison"].iterrows():
        fig.add_scatter(x=[row["Volatility"]], y=[row["Expected Return"]], mode="markers",
                        marker=dict(size=14, color=COLORS[row["Portfolio"]]), name=row["Portfolio"])
    stocks = results["stocks"]
    fig.add_scatter(x=stocks["Volatility"], y=stocks["Annual Return"], mode="markers+text", text=stocks.index,
                    textposition="top center", marker=dict(size=7, color="#c3c2b7"), name="Single stocks")
    fig.update_layout(title="Efficient Frontier", xaxis_title="Volatility (risk)", yaxis_title="Expected return",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", height=500)
    st.plotly_chart(fig, width="stretch")

    fig = px.line(results["growth"], title=f"Growth of ${amount:,.0f} over the last 2 years",
                  color_discrete_map=COLORS)
    fig.update_layout(yaxis_title="Value ($)", xaxis_title="", legend_title="")
    st.plotly_chart(fig, width="stretch")

# ---------------- Risk ----------------
with tab3:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Beta vs SPY", f"{metrics['Beta vs SPY']:.2f}", help=METRIC_HELP["Beta vs SPY"])
    col2.metric("Max Drawdown", f"{metrics['Max Drawdown']:.1%}", help=METRIC_HELP["Max Drawdown"])
    var_dollars = metrics["VaR 95% Historical (1 day)"] * amount
    col3.metric("VaR 95% (1 day)", f"{metrics['VaR 95% Historical (1 day)']:.2%} ≈ ${var_dollars:,.0f}",
                help=METRIC_HELP["VaR 95% Historical (1 day)"])
    col4.metric("Top-3 Share", f"{metrics['Top-3 Share']:.1%}", help=METRIC_HELP["Top-3 Share"])

    st.subheader("What the numbers mean")
    for name, value in metrics.items():
        shown = f"{value:.2f}" if name in ("Sharpe Ratio", "Beta vs SPY") else f"{value:.2%}"
        st.markdown(f"**{name}: {shown}** — {METRIC_HELP[name]}")

    st.subheader("Things to watch")
    if results["tips"]:
        for tip in results["tips"]:
            st.warning(tip)
    else:
        st.success("No big risk warnings for this portfolio.")

    fig = px.imshow(results["correlation"], color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    text_auto=".2f", title="Correlation between stocks")
    fig.update_layout(height=550)
    st.plotly_chart(fig, width="stretch")
    st.caption("1 = the stocks move exactly together, 0 = no connection, -1 = they move in opposite directions.")

# ---------------- Rebalance ----------------
with tab4:
    st.write("Saved your portfolio earlier? Upload the Excel report (sheet 'Portfolio'). "
             "The app checks today's prices and tells you what to buy or sell to get back to your target weights.")
    saved_file = st.file_uploader("Saved portfolio report (.xlsx)", type=["xlsx"], key="saved")
    threshold = st.slider("Rebalance only if a weight moved more than (%)", 1, 20, 5) / 100
    if saved_file is not None:
        try:
            saved = read_saved_portfolio(saved_file)
            saved_prices = get_prices(tuple(saved["Ticker"]), "5d")
            if saved_prices.empty:
                raise ValueError("Yahoo Finance did not return prices. Please try again later.")
            plan = rebalance_plan(saved, last_prices(saved_prices), threshold)
        except Exception as error:
            st.error(f"Could not rebalance: {error}")
            st.stop()

        missing = set(saved["Ticker"]) - set(plan["Ticker"])
        if missing:
            st.warning("No price for: " + ", ".join(missing) + ". These stocks were skipped.")
        col1, col2, col3 = st.columns(3)
        col1.metric("Portfolio Value Today", f"${plan['Value ($)'].sum():,.2f}")
        col2.metric("Biggest Drift", f"{plan['Drift'].abs().max():.1%}")
        col3.metric("Trades Needed", int((plan["Action"] != "HOLD").sum()))
        st.dataframe(plan, hide_index=True, width="stretch",
                     column_config={name: st.column_config.NumberColumn(format="percent")
                                    for name in ["Target Weight", "Current Weight", "Drift"]})
        if (plan["Action"] == "HOLD").all():
            st.success("All weights are close to the targets. No trades needed.")

st.divider()
st.caption("Disclaimer: this is a student project, not investment advice. "
           "Past returns do not guarantee future results.")
