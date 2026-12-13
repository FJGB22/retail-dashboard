"""The calculations behind each decision on the dashboard.

Every function here takes plain DataFrames and returns plain values or DataFrames, with no
Streamlit inside, so each one can be tested on a tiny hand-made table.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------------------------
# Summary page
# ---------------------------------------------------------------------------------------------


def pct_change(new: float, old: float | None) -> float | None:
    """(new - old) / old, or None when there is nothing fair to compare against."""
    if old is None or pd.isna(old) or old == 0:
        return None
    return float((new - old) / old)


def kpi_change(monthly: pd.DataFrame, month: pd.Timestamp) -> dict:
    """Revenue, orders and customers for `month`, with the change against the month before and
    against the same month a year earlier.

    `monthly` has one row per month: month (first day), revenue, orders, customers.
    A comparison month that is not in the data gives None, not 0%, because "no data" and
    "no change" mean different things on a KPI card.
    """
    by_month = monthly.set_index(pd.to_datetime(monthly["month"]))
    month = pd.Timestamp(month)
    if month not in by_month.index:
        raise KeyError(f"{month:%Y-%m} is not in the monthly table")

    previous = month - pd.DateOffset(months=1)
    last_year = month - pd.DateOffset(years=1)
    out = {}
    for col in ["revenue", "orders", "customers"]:
        value = float(by_month.at[month, col])
        prev = by_month[col].get(previous)
        year = by_month[col].get(last_year)
        out[col] = {
            "value": value,
            "vs_previous_month": pct_change(value, prev),
            "vs_last_year": pct_change(value, year),
        }
    return out


def cohort_matrix(cohorts: pd.DataFrame, last_month: pd.Timestamp) -> pd.DataFrame:
    """Turn the long cohort table into a grid: one row per cohort, one column per month number.

    `cohorts` comes from retail-customer-sql: cohort_month, month_number, customers,
    cohort_size, retention. It has NO row for a month in which nobody from the cohort bought.

    Rules for the grid:
    - index = cohort_month (oldest first), columns = month_number 0, 1, 2, ...
    - a missing row inside the data means nobody came back that month, so the cell is 0.0
    - a cell after `last_month` (the last month in the data) has not happened yet, so it is NaN.
      A 0 there would look like everybody left.
    - month 0 is always 1.0, because every customer in a cohort bought in that month.
    """
    # TODO(Jonathan): build the grid. Suggested steps:
    #   1. pivot cohorts to index=cohort_month, columns=month_number, values=retention
    #   2. reindex the columns so every month number from 0 to the largest one is present
    #   3. fill the holes with 0.0
    #   4. set every cell whose calendar month is after last_month back to NaN
    #      (calendar month = cohort_month + month_number months)
    raise NotImplementedError("cohort_matrix")


# ---------------------------------------------------------------------------------------------
# Customers page
# ---------------------------------------------------------------------------------------------

RANKINGS = {
    "priority": "Churn risk x 12-month revenue",
    "risk": "Churn risk only",
}


def contact_list(scores: pd.DataFrame, n: int, rank_by: str = "priority") -> pd.DataFrame:
    """The `n` customers the team should contact first.

    `scores` has one row per active customer at one cutoff: customer_id, risk (the churn
    model's score, 0 to 1), revenue_12m (what the customer spent in the year before the cutoff)
    and any extra columns, which are kept.

    Rules:
    - add a column `priority` = risk * revenue_12m. It is a ranking score, not money: the
      model's risks run too high (see customer-churn-model), so do not label it "revenue at risk".
    - sort by `rank_by` ("priority" or "risk"), highest first. Break ties by customer_id so the
      same data always gives the same list.
    - keep the first n rows, add `rank` (1, 2, 3, ...) as the first column, reset the index.
    - n larger than the number of customers returns everyone; n < 1 raises ValueError;
      an unknown rank_by raises ValueError.
    """
    # TODO(Jonathan): write it. Look at how kpi_change checks its input before doing the work,
    # and at sort_values(..., ascending=[False, True]) for the tie-break.
    raise NotImplementedError("contact_list")


def catch_rate(scored: pd.DataFrame, n: int, rank_by: str = "priority") -> dict:
    """How well a contact list of size `n` would have worked at a cutoff whose outcome is known.

    `scored` is like contact_list's input plus `churned` (1 = bought nothing in the next 90 days).
    Returns the share of all churners on the list, the share of the list who really churned,
    and the share of churners' 12-month revenue that the list covers.
    """
    if scored["churned"].isna().any():
        raise ValueError("catch_rate needs a cutoff whose outcomes are known")
    picked = contact_list(scored, n, rank_by)
    churners = scored[scored["churned"] == 1]
    found = picked[picked["churned"] == 1]
    lost_revenue = churners["revenue_12m"].sum()
    return {
        "contacted": len(picked),
        "churners_found": len(found) / len(churners) if len(churners) else np.nan,
        "precision": float(picked["churned"].mean()),
        "churned_revenue_covered": (
            found["revenue_12m"].sum() / lost_revenue if lost_revenue else np.nan
        ),
    }


# ---------------------------------------------------------------------------------------------
# Stock page. wape and bias are copied from retail-forecast-check, so both projects score
# forecasts the same way.
# ---------------------------------------------------------------------------------------------


def wape(actual: pd.Series, forecast: pd.Series) -> float:
    """Weighted absolute percentage error: total miss / total actual."""
    total = actual.sum()
    if total == 0:
        return np.nan
    return float((actual - forecast).abs().sum() / total)


def bias(actual: pd.Series, forecast: pd.Series) -> float:
    """Positive = forecasts too high (overstock risk), negative = too low (stockout risk)."""
    total = actual.sum()
    if total == 0:
        return np.nan
    return float((forecast - actual).sum() / total)


BIAS_LIMIT = 0.15  # past 15% in one direction, the forecast needs a manual correction


def product_scorecard(
    forecasts: pd.DataFrame, method: str, limit: float = BIAS_LIMIT
) -> pd.DataFrame:
    """One row per product: how one forecasting method did over the backtest weeks.

    `forecasts` comes from export_tables.py: week, stock_code, method, actual, forecast, kind.
    Only rows with kind == "backtest" and the given method count (kind == "next_week" rows have
    no actual yet).

    Output columns: stock_code, weeks, wape, bias, flag, sorted by the size of the bias
    (largest first, positive or negative), then stock_code.
    flag is:
    - "under-forecast" when bias < -limit (stockout risk)
    - "over-forecast"  when bias >  limit (overstock risk)
    - "no sales"       when the product sold nothing in those weeks (bias is NaN)
    - "ok"             otherwise
    An unknown method raises ValueError.
    """
    # TODO(Jonathan): filter, group by stock_code, use wape() and bias() above on each group,
    # then add the flag. np.select is one tidy way to turn several conditions into labels.
    raise NotImplementedError("product_scorecard")
