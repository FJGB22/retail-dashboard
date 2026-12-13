# Retail decisions dashboard

An interactive dashboard on one million real retail transactions that answers three questions a
small online shop asks every week:

1. **How are we doing?** Revenue, orders and customers for the last full month, against the month
   before and the same month last year; which customer segments carry the revenue; whether new
   customers come back.
2. **Who should the retention team contact this week?** Customers ranked by churn risk times what
   they spent in the last year, with a check of how a list like that would have worked on a past
   month whose outcome is known.
3. **Which stock forecast can the buyer trust?** Forecast against actual for the top 20 products,
   with a warning on every product where the forecast has run too low or too high.

<!-- TODO: live link, 10-second GIF, and one finding in a sentence, once deployed. -->

## Where the numbers come from

The dashboard does not train or clean anything itself. It reuses three earlier projects on the same
data and reads small tables exported from them:

| Project | What the dashboard takes from it |
|---|---|
| [retail-customer-sql](https://github.com/FJGB22/retail-customer-sql) | monthly revenue, RFM segments, cohort retention (SQL views in DuckDB) |
| [customer-churn-model](https://github.com/FJGB22/customer-churn-model) | churn risk from the logistic regression, with the same time-based training cutoffs |
| [retail-forecast-check](https://github.com/FJGB22/retail-forecast-check) | weekly units, the 12-week one-step-ahead backtest, and next week's forecast |

Data: *Online Retail II*, UCI Machine Learning Repository: real invoice lines from a UK online
retailer, December 2009 to December 2011. See the dataset page for its citation and license. The
raw file is not in this repo; only the exported tables in `data/` are, a few hundred kilobytes in
all.

## Decisions worth explaining

<!-- TODO: check the first point against the numbers from the real export before publishing. -->

- **The list ranks by risk x 12-month revenue, not risk alone.** On the test month, ranking by risk
  alone finds more of the customers who leave, but ranking with revenue covers more of the money
  they take with them. The Customers page shows both, so the choice is visible.
- **Risk is shown as a ranking, not a promise.** The churn model's average predicted risk is higher
  than the real churn rate (see customer-churn-model), so the priority score is never labelled as
  revenue at risk.
- **A forecast is flagged when its bias passes 15% in one direction.** WAPE says how big the misses
  are; bias says which way they go, and that is what changes an order: an under-forecast means
  order more than it says.
- **The last month is left out of the KPI cards and cohorts.** The data stops on 9 December 2011,
  so December would look like a collapse.

## How it is organised

| File | What it does |
|---|---|
| `scripts/export_tables.py` | runs the three projects' code once and writes `data/*.parquet` and `data/meta.json` |
| `scripts/make_demo_data.py` | fake transactions with the same columns, to try the pipeline without the real file |
| `src/metrics.py` | every calculation behind a decision, free of Streamlit so it can be tested |
| `src/data.py` | reads the exported tables and checks their columns |
| `streamlit_app.py`, `views/` | the three pages |
| `tests/` | hand-checkable tests for every function in `src/metrics.py`, and a smoke test per page |

## Run

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    pip install -r requirements-dev.txt
    python -m pytest -q
    streamlit run streamlit_app.py

To rebuild `data/` from the raw file, clone the three projects next to this one and run:

    python scripts/export_tables.py ../customer-churn-model/data/online_retail_II.parquet --repos ..

The deployed app installs only `requirements.txt`: Streamlit, pandas, pyarrow and Altair.
