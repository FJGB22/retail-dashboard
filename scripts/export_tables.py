"""Build the small tables the dashboard reads, by reusing your three retail projects.

Run it once on your laptop, where the data file and the three repos are. The app itself never
touches the 1-million-row file: it only reads the tables this script writes to data/.

    python scripts/export_tables.py data/online_retail_II.xlsx --repos ..

--repos is the folder that holds retail-customer-sql, customer-churn-model and
retail-forecast-check side by side (default: the folder above this repo).
"""

import argparse
import importlib
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

REPOS = ["retail-customer-sql", "customer-churn-model", "retail-forecast-check"]

# Same choices as customer-churn-model/run.py, so the scores match that project's README.
FIRST_CUTOFF = date(2010, 12, 1)
TEST_CUTOFF = date(2011, 9, 1)

# Same choices as the retail-forecast-check README results.
TOP_PRODUCTS = 20
HOLDOUT_WEEKS = 12


def import_src(repo: Path, alias: str):
    """Import a repo's `src` package under another name.

    All three repos call their package `src`, so a plain `import src` would load whichever
    comes first on sys.path and silently use the wrong code for the other two.
    """
    init = repo / "src" / "__init__.py"
    if not init.exists():
        raise SystemExit(f"{repo} has no src/__init__.py; is --repos pointing at the right folder?")
    spec = importlib.util.spec_from_file_location(
        alias, init, submodule_search_locations=[str(repo / "src")]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[alias] = package
    spec.loader.exec_module(package)
    return package


def run_sql_files(con: duckdb.DuckDBPyConnection, paths: list[Path]) -> None:
    for path in paths:
        try:
            con.execute(path.read_text(encoding="utf-8")).fetchall()
        except duckdb.Error as error:
            raise RuntimeError(f"{path} failed: {error}") from error


def customer_tables(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Monthly revenue, RFM segments and cohort retention, straight from the SQL views."""
    return {
        "monthly_revenue": con.sql("SELECT * FROM monthly_revenue").df(),
        "rfm_segments": con.sql("SELECT * FROM customer_rfm").df(),
        "cohort_retention": con.sql("SELECT * FROM cohort_retention").df(),
    }


def revenue_12m(con: duckdb.DuckDBPyConnection, cutoff: date) -> pd.DataFrame:
    """What each customer spent in the 365 days before `cutoff`: the value side of the list."""
    return con.execute(
        """
        SELECT customer_id, round(sum(revenue), 2) AS revenue_12m
        FROM clean_sales
        WHERE customer_id IS NOT NULL
          AND invoice_date <  $cutoff::TIMESTAMP
          AND invoice_date >= $cutoff::TIMESTAMP - INTERVAL 365 DAY
        GROUP BY customer_id
        """,
        {"cutoff": cutoff},
    ).df()


def churn_scores(con: duckdb.DuckDBPyConnection, churn) -> tuple[pd.DataFrame, dict]:
    """Logistic regression scores at two cutoffs.

    - TEST_CUTOFF (1 Sep 2011): the outcome is known, so the app can show how a contact list
      would have worked. Trained only on cutoffs before it, exactly like the churn project.
    - the day after the data ends: the list for "this week". Trained on every cutoff whose
      90-day outcome is known. There is no label here, because that future is not in the data.
    """
    ds, models, metrics = churn.dataset, churn.models, churn.metrics
    keep = ["customer_id", "risk", "churned", "recency_days", "orders", "revenue_last_90d"]
    frames, check = [], {}

    # 1. Test cutoff, outcome known.
    train = ds.stack(con, ds.train_cutoffs_before(TEST_CUTOFF, FIRST_CUTOFF))
    test = ds.snapshot(con, TEST_CUTOFF)
    model = models.logistic().fit(train[ds.FEATURES], train["churned"])
    test["risk"] = model.predict_proba(test[ds.FEATURES])[:, 1]
    ev = metrics.evaluate(test["churned"], test["risk"])
    check["test_roc_auc"] = round(ev["roc_auc"], 3)
    check["test_churn_rate"] = round(ev["churn_rate"], 3)
    check["test_mean_risk"] = round(ev["mean_score"], 3)
    frames.append(test[keep].assign(cutoff=pd.Timestamp(TEST_CUTOFF)))

    # 2. Latest cutoff, outcome unknown. snapshot() refuses it on purpose (no label window),
    # so read the features directly with the same 180-day "active customer" rule.
    latest = ds.data_end(con)
    train = ds.stack(con, ds.train_cutoffs_before(latest, FIRST_CUTOFF))
    now = con.execute(
        """
        SELECT * FROM customer_features($cutoff)
        WHERE recency_days < $active
        ORDER BY customer_id
        """,
        {"cutoff": latest, "active": ds.ACTIVE_DAYS},
    ).df()
    model = models.logistic().fit(train[ds.FEATURES], train["churned"])
    now["risk"] = model.predict_proba(now[ds.FEATURES])[:, 1]
    now["churned"] = pd.NA
    frames.append(now[keep].assign(cutoff=pd.Timestamp(latest)))

    out = []
    for frame in frames:
        cutoff = frame["cutoff"].iloc[0].date()
        out.append(frame.merge(revenue_12m(con, cutoff), on="customer_id", how="left"))
    scores = pd.concat(out, ignore_index=True)
    scores["revenue_12m"] = scores["revenue_12m"].fillna(0.0)
    scores["churned"] = scores["churned"].astype("Int64")
    check["latest_cutoff"] = str(latest)
    check["latest_active_customers"] = len(now)
    return scores, check


def forecast_tables(con: duckdb.DuckDBPyConnection, fc) -> dict[str, pd.DataFrame]:
    """Weekly units, the 12-week backtest, and next week's forecast for the top products."""
    # retail-forecast-check works on the original Excel column names.
    raw = con.sql("SELECT * FROM raw").df()
    raw = raw.rename(columns={v: k for k, v in fc.load_rename.items()})
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
    sales, _ = fc.clean.clean_sales(raw)
    codes = fc.weekly.top_products(sales, TOP_PRODUCTS)
    weekly = fc.weekly.weekly_units(sales, codes)

    backtest = fc.forecast.backtest(weekly, HOLDOUT_WEEKS).assign(kind="backtest")
    next_week = weekly.index[-1] + pd.Timedelta(days=7)
    ahead = pd.DataFrame(
        [
            {
                "week": next_week,
                "StockCode": code,
                "method": name,
                "actual": float("nan"),
                "forecast": method(weekly[code]),
                "kind": "next_week",
            }
            for code in codes
            for name, method in fc.forecast.METHODS.items()
        ]
    )
    forecasts = pd.concat([backtest, ahead], ignore_index=True)
    forecasts = forecasts.rename(columns={"StockCode": "stock_code"})

    units = weekly.reset_index().melt(id_vars="week", var_name="stock_code", value_name="units")

    # The most common description per code; a few codes were renamed over the two years.
    names = (
        sales[sales["StockCode"].isin(codes)]
        .groupby(["StockCode", "Description"])
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["StockCode", "n", "Description"], ascending=[True, False, True])
        .drop_duplicates("StockCode")
    )
    revenue = sales.groupby("StockCode")["Revenue"].sum()
    products = pd.DataFrame({"stock_code": codes, "revenue_rank": range(1, len(codes) + 1)})
    products["description"] = products["stock_code"].map(
        names.set_index("StockCode")["Description"]
    )
    products["revenue"] = products["stock_code"].map(revenue).round(2)
    return {"weekly_units": units, "forecasts": forecasts, "products": products}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="online_retail_II.xlsx, or the .parquet copy your repos made")
    parser.add_argument("--repos", default="..", help="folder that holds the three retail repos")
    parser.add_argument("--out", default="data", help="where to write the tables")
    parser.add_argument("--demo", action="store_true", help="say the input is fake demo data")
    args = parser.parse_args()

    root = Path(args.repos).resolve()
    missing = [r for r in REPOS if not (root / r).is_dir()]
    if missing:
        raise SystemExit(f"not found in {root}: {', '.join(missing)}")

    # Load the raw rows once, with customer-churn-model's loader (it accepts .xlsx or .parquet).
    churn = import_src(root / "customer-churn-model", "churn_src")
    for name in ["db", "dataset", "models", "metrics"]:
        setattr(churn, name, importlib.import_module(f"churn_src.{name}"))
    con = duckdb.connect()
    churn.db.load_raw(con, args.data)

    # SQL views from retail-customer-sql (its 01 defines clean_sales), then the churn macros.
    # Both projects use the same cleaning rules, checked by a test in retail-customer-sql.
    run_sql_files(con, sorted((root / "retail-customer-sql" / "sql").glob("*.sql")))
    run_sql_files(con, sorted((root / "customer-churn-model" / "sql").glob("0[2-9]_*.sql")))

    fc = import_src(root / "retail-forecast-check", "forecast_src")
    for name in ["clean", "weekly", "forecast"]:
        setattr(fc, name, importlib.import_module(f"forecast_src.{name}"))
    fc.load_rename = churn.db.RENAME

    tables = customer_tables(con)
    tables["churn_scores"], check = churn_scores(con, churn)
    tables.update(forecast_tables(con, fc))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name:<18}{len(df):>8,} rows")

    clean_rows = con.sql("SELECT count(*) FROM clean_sales").fetchall()[0][0]
    first, last = con.sql(
        "SELECT min(invoice_date), max(invoice_date) FROM clean_sales"
    ).fetchall()[0]
    meta = {
        "demo_data": args.demo,
        "source_file": Path(args.data).name,
        "clean_rows": clean_rows,
        "first_sale": str(first.date()),
        "last_sale": str(last.date()),
        "test_cutoff": str(TEST_CUTOFF),
        "top_products": TOP_PRODUCTS,
        "holdout_weeks": HOLDOUT_WEEKS,
        **check,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    if not args.demo:
        print("compare: churn README says test ROC-AUC 0.762 and 1,003,213 clean rows")


if __name__ == "__main__":
    main()
