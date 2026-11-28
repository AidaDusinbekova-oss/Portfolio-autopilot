# report.py
# Export the results to an Excel file with 4 sheets: Portfolio, Comparison, Risk, Correlation.

from io import BytesIO

import pandas as pd

from calculations import METRIC_HELP


def make_excel_report(results):
    """Write the 4 sheets into an Excel file and return it as bytes."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        # Portfolio sheet is also used later for rebalancing (needs Ticker, Shares, Target Weight)
        results["shares"].to_excel(writer, sheet_name="Portfolio", index=False)

        comparison = results["comparison"]
        comparison.to_excel(writer, sheet_name="Comparison", index=False)
        weights = pd.DataFrame(results["portfolios"])
        weights.index.name = "Ticker"
        weights.to_excel(writer, sheet_name="Comparison", startrow=len(comparison) + 3)

        risk = pd.DataFrame({
            "Metric": list(results["metrics"].keys()),
            "Value": list(results["metrics"].values()),
            "What it means": [METRIC_HELP.get(name, "") for name in results["metrics"]],
        })
        money = pd.DataFrame({
            "Metric": ["Amount to invest ($)", "Invested ($)", "Cash left ($)"],
            "Value": [results["amount"], results["amount"] - results["cash_left"], results["cash_left"]],
            "What it means": ["", "Money spent on whole shares", "Money left because shares are bought in whole numbers"],
        })
        pd.concat([risk, money]).to_excel(writer, sheet_name="Risk", index=False)

        results["correlation"].round(2).to_excel(writer, sheet_name="Correlation")
        set_column_widths(writer)
    return output.getvalue()


def set_column_widths(writer):
    """Make columns wide enough to read."""
    for sheet in writer.sheets.values():
        for column in sheet.columns:
            width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)
            sheet.column_dimensions[column[0].column_letter].width = min(max(width + 2, 10), 70)
