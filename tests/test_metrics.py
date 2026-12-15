"""Every expected number below can be checked by hand from the tiny tables in each test."""

import numpy as np
import pandas as pd
import pytest

from src import metrics as m

# ---------------------------------------------------------------------------------------------
# kpi_change (already written: read these first, they show the pattern)
# ---------------------------------------------------------------------------------------------


def monthly_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": pd.to_datetime(["2010-10-01", "2010-11-01", "2011-10-01", "2011-11-01"]),
            "revenue": [100.0, 200.0, 300.0, 240.0],
            "orders": [10, 20, 30, 30],
            "customers": [5, 8, 0, 6],
        }
    )


def test_kpi_change_compares_with_previous_month_and_last_year():
    k = m.kpi_change(monthly_table(), pd.Timestamp("2011-11-01"))
    assert k["revenue"]["value"] == 240.0
    assert k["revenue"]["vs_previous_month"] == pytest.approx(-0.2)  # 240 vs 300
    assert k["revenue"]["vs_last_year"] == pytest.approx(0.2)  # 240 vs 200
    assert k["orders"]["vs_previous_month"] == pytest.approx(0.0)


def test_kpi_change_gives_none_when_there_is_nothing_to_compare():
    k = m.kpi_change(monthly_table(), pd.Timestamp("2010-10-01"))
    assert k["revenue"]["vs_previous_month"] is None  # September 2010 is not in the table
    assert k["revenue"]["vs_last_year"] is None
    k = m.kpi_change(monthly_table(), pd.Timestamp("2011-11-01"))
    assert k["customers"]["vs_previous_month"] is None  # October 2011 had 0 customers


def test_kpi_change_rejects_a_month_that_is_not_there():
    with pytest.raises(KeyError):
        m.kpi_change(monthly_table(), pd.Timestamp("2012-01-01"))


# ---------------------------------------------------------------------------------------------
# cohort_matrix
# ---------------------------------------------------------------------------------------------


def cohort_table() -> pd.DataFrame:
    # Cohort Jan: 10 customers, 4 back in Feb, nobody in Mar (no row), 2 in Apr.
    # Cohort Feb: 5 customers, 1 back in Mar. The data ends in April.
    rows = [
        ("2011-01-01", 0, 10),
        ("2011-01-01", 1, 4),
        ("2011-01-01", 3, 2),
        ("2011-02-01", 0, 5),
        ("2011-02-01", 1, 1),
    ]
    df = pd.DataFrame(rows, columns=["cohort_month", "month_number", "customers"])
    df["cohort_month"] = pd.to_datetime(df["cohort_month"])
    df["cohort_size"] = df.groupby("cohort_month")["customers"].transform("max")
    df["retention"] = df["customers"] / df["cohort_size"]
    return df


def test_cohort_matrix_shape_and_values():
    grid = m.cohort_matrix(cohort_table(), pd.Timestamp("2011-04-01"))
    assert list(grid.index) == list(pd.to_datetime(["2011-01-01", "2011-02-01"]))
    assert list(grid.columns) == [0, 1, 2, 3]
    assert grid.loc["2011-01-01"].tolist() == pytest.approx([1.0, 0.4, 0.0, 0.2])


def test_cohort_matrix_missing_month_inside_the_data_is_zero():
    grid = m.cohort_matrix(cohort_table(), pd.Timestamp("2011-04-01"))
    assert grid.loc["2011-01-01", 2] == 0.0  # March: nobody from January came back
    assert grid.loc["2011-02-01", 2] == 0.0  # April: nobody from February came back


def test_cohort_matrix_hole_in_an_existing_column_is_zero():
    # March cohort has no row for month 1, but column 1 exists because of other cohorts.
    extra = pd.DataFrame(
        {
            "cohort_month": pd.to_datetime(["2011-03-01"]),
            "month_number": [0],
            "customers": [4],
            "cohort_size": [4],
            "retention": [1.0],
        }
    )
    grid = m.cohort_matrix(pd.concat([cohort_table(), extra]), pd.Timestamp("2011-04-01"))
    assert grid.loc["2011-03-01", 1] == 0.0  # April: inside the data, nobody came back


def test_cohort_matrix_future_cells_are_empty_not_zero():
    grid = m.cohort_matrix(cohort_table(), pd.Timestamp("2011-04-01"))
    # February + 3 months = May, which is after the data ends.
    assert np.isnan(grid.loc["2011-02-01", 3])


# ---------------------------------------------------------------------------------------------
# contact_list and catch_rate
# ---------------------------------------------------------------------------------------------


def scores_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["a", "b", "c", "d", "e"],
            "risk": [0.9, 0.5, 0.5, 0.2, 0.8],
            "revenue_12m": [100.0, 1000.0, 1000.0, 50.0, 0.0],
            "country": ["UK", "UK", "FR", "UK", "DE"],
            "churned": [1, 0, 1, 0, 1],
        }
    )


def test_contact_list_ranks_by_priority():
    out = m.contact_list(scores_table(), 3)
    # priorities: a 90, b 500, c 500, d 10, e 0 -> b and c tie, broken by customer_id
    assert out["customer_id"].tolist() == ["b", "c", "a"]
    assert out["rank"].tolist() == [1, 2, 3]
    assert out["priority"].tolist() == pytest.approx([500.0, 500.0, 90.0])
    assert list(out.columns)[0] == "rank"
    assert "country" in out.columns  # extra columns are kept


def test_contact_list_can_rank_by_risk_alone():
    out = m.contact_list(scores_table(), 2, rank_by="risk")
    assert out["customer_id"].tolist() == ["a", "e"]


def test_contact_list_edge_cases():
    assert len(m.contact_list(scores_table(), 99)) == 5
    with pytest.raises(ValueError):
        m.contact_list(scores_table(), 0)
    with pytest.raises(ValueError):
        m.contact_list(scores_table(), 2, rank_by="revenue")


def test_contact_list_does_not_change_its_input():
    df = scores_table()
    m.contact_list(df, 2)
    assert "priority" not in df.columns


def test_catch_rate_on_a_known_outcome():
    # Top 2 by priority = b (stayed) and c (churned).
    r = m.catch_rate(scores_table(), 2)
    assert r["contacted"] == 2
    assert r["churners_found"] == pytest.approx(1 / 3)  # c out of a, c, e
    assert r["precision"] == pytest.approx(0.5)
    assert r["churned_revenue_covered"] == pytest.approx(1000 / 1100)  # c out of a + c + e
    # Top 2 by risk = a and e, both churned, but together they spent only 100.
    r = m.catch_rate(scores_table(), 2, rank_by="risk")
    assert r["churners_found"] == pytest.approx(2 / 3)
    assert r["churned_revenue_covered"] == pytest.approx(100 / 1100)


def test_catch_rate_refuses_unknown_outcomes():
    df = scores_table().astype({"churned": "Int64"})
    df.loc[0, "churned"] = pd.NA
    with pytest.raises(ValueError):
        m.catch_rate(df, 2)


# ---------------------------------------------------------------------------------------------
# wape, bias, product_scorecard
# ---------------------------------------------------------------------------------------------


def test_wape_and_bias():
    actual = pd.Series([10.0, 10.0])
    forecast = pd.Series([12.0, 4.0])
    assert m.wape(actual, forecast) == pytest.approx(0.4)  # (2 + 6) / 20
    assert m.bias(actual, forecast) == pytest.approx(-0.2)  # (2 - 6) / 20
    assert np.isnan(m.bias(pd.Series([0.0]), pd.Series([3.0])))


def forecast_table() -> pd.DataFrame:
    rows = []
    # P1: actual 10, 10; forecast 7, 7 -> bias -0.3 (under). P2: forecast 11, 10 -> bias +0.05.
    # P3: never sold. "last_week" rows and the next_week row must be ignored.
    for week, a1, f1, a2, f2 in [("2011-11-21", 10, 7, 10, 11), ("2011-11-28", 10, 7, 10, 10)]:
        rows += [
            (week, "P1", "moving_avg_4", a1, f1, "backtest"),
            (week, "P2", "moving_avg_4", a2, f2, "backtest"),
            (week, "P3", "moving_avg_4", 0, 1, "backtest"),
            (week, "P1", "last_week", a1, 50, "backtest"),
        ]
    rows.append(("2011-12-05", "P1", "moving_avg_4", np.nan, 999, "next_week"))
    df = pd.DataFrame(rows, columns=["week", "stock_code", "method", "actual", "forecast", "kind"])
    df["week"] = pd.to_datetime(df["week"])
    return df


def test_product_scorecard_values_and_flags():
    card = m.product_scorecard(forecast_table(), "moving_avg_4").set_index("stock_code")
    assert card.loc["P1", "weeks"] == 2  # the next_week row is not counted
    assert card.loc["P1", "bias"] == pytest.approx(-0.3)
    assert card.loc["P1", "wape"] == pytest.approx(0.3)
    assert card.loc["P1", "flag"] == "under-forecast"
    assert card.loc["P2", "bias"] == pytest.approx(0.05)
    assert card.loc["P2", "flag"] == "ok"
    assert card.loc["P3", "flag"] == "no sales"


def test_product_scorecard_sorts_by_size_of_bias():
    card = m.product_scorecard(forecast_table(), "moving_avg_4")
    assert card["stock_code"].tolist()[:2] == ["P1", "P2"]  # |-0.3| before |0.05|, NaN last
    assert list(card.columns) == ["stock_code", "weeks", "wape", "bias", "flag"]


def test_product_scorecard_limit_and_unknown_method():
    card = m.product_scorecard(forecast_table(), "moving_avg_4", limit=0.01)
    assert card.set_index("stock_code").loc["P2", "flag"] == "over-forecast"
    with pytest.raises(ValueError):
        m.product_scorecard(forecast_table(), "prophet")
    only_next_week = forecast_table().assign(kind="next_week")
    with pytest.raises(ValueError, match="no backtest rows"):
        m.product_scorecard(only_next_week, "moving_avg_4")
