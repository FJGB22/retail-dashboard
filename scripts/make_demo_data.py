"""Make a fake transaction file with the same columns and date range as Online Retail II.

It exists so the export script and the app can be tried end to end without the real file
(for example on a machine that cannot download it). Every number it produces is made up:
never publish tables exported from it.

    python scripts/make_demo_data.py raw/demo_transactions.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2009-12-01")
END = pd.Timestamp("2011-12-09 17:00")  # the real file ends on this day
COUNTRIES = ["United Kingdom"] * 9 + ["Germany", "France", "EIRE", "Netherlands"]


def seasonal_weight(day: pd.Timestamp) -> float:
    """Busier from September to November, like the real shop's run-up to Christmas."""
    return {9: 1.4, 10: 1.7, 11: 2.0, 12: 1.2, 1: 0.7}.get(day.month, 1.0)


def make(n_customers: int = 900, n_products: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    codes = [f"{20000 + i * 137:05d}" + ("A" if i % 7 == 0 else "") for i in range(n_products)]
    prices = rng.lognormal(mean=0.8, sigma=0.6, size=n_products).round(2)
    popularity = rng.dirichlet(np.full(n_products, 0.6))

    days = pd.date_range(START.normalize(), END.normalize(), freq="D")
    rows, invoice_no = [], 489000

    def add_order(customer, country, day, cancel=False):
        nonlocal invoice_no
        invoice_no += 1
        invoice = ("C" if cancel else "") + str(invoice_no)
        when = day + pd.Timedelta(hours=int(rng.integers(8, 18)), minutes=int(rng.integers(0, 60)))
        for p in rng.choice(n_products, size=int(rng.integers(2, 12)), p=popularity, replace=False):
            qty = int(rng.geometric(0.15))
            rows.append(
                (
                    invoice,
                    codes[p],
                    f"PRODUCT {codes[p]}",
                    -qty if cancel else qty,
                    when,
                    float(prices[p]),
                    customer,
                    country,
                )
            )
        if rng.random() < 0.3:  # postage line: not a product, the cleaning step must drop it
            rows.append((invoice, "POST", "POSTAGE", 1, when, 18.0, customer, country))

    for c in range(n_customers):
        customer = str(12346 + c)
        country = COUNTRIES[int(rng.integers(len(COUNTRIES)))]
        first = days[int(rng.integers(len(days)))]
        lifetime = pd.Timedelta(days=float(rng.exponential(300)))
        orders_per_day = float(rng.lognormal(mean=-3.6, sigma=0.9))
        for day in days[(days >= first) & (days <= first + lifetime)]:
            if rng.random() < orders_per_day * seasonal_weight(day):
                add_order(customer, country, day, cancel=rng.random() < 0.03)

    for day in days:  # guest orders: no customer ID, still count toward revenue
        if rng.random() < 0.4 * seasonal_weight(day):
            add_order(None, "United Kingdom", day)

    df = pd.DataFrame(
        rows,
        columns=[
            "invoice",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "price",
            "customer_id",
            "country",
        ],
    )
    df = df[df["invoice_date"] <= END]
    df["customer_id"] = df["customer_id"].astype("string")
    return df.sort_values(["invoice_date", "invoice"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", help="where to write the .parquet file")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = make()
    df.to_parquet(out, index=False)
    print(f"wrote {len(df):,} fake rows, {df['customer_id'].nunique():,} customers, to {out}")


if __name__ == "__main__":
    main()
