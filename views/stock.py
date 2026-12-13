import altair as alt
import pandas as pd
import streamlit as st

from src import metrics
from views.common import BLUE, ORANGE, header, not_written, pct, table

METHODS = {
    "moving_avg_4": "4-week average",
    "last_week": "Last week",
    "same_week_last_year": "Same week last year",
}
FLAGS = {
    "under-forecast": "▼ Under-forecast",
    "over-forecast": "▲ Over-forecast",
    "no sales": "No sales",
    "ok": "OK",
}

info = header(
    "Stock forecasts",
    "Which forecast can the buyer trust for next week's order, and for which products "
    "does it need a correction?",
)

forecasts = table("forecasts")
products = table("products").set_index("stock_code")
weekly = table("weekly_units")
backtest = forecasts[forecasts["kind"] == "backtest"]

# --- Which method overall --------------------------------------------------------------------
overall = pd.DataFrame(
    [
        {
            "method": key,
            "wape": metrics.wape(g["actual"], g["forecast"]),
            "bias": metrics.bias(g["actual"], g["forecast"]),
        }
        for key, g in backtest.dropna(subset=["forecast"]).groupby("method")
    ]
).sort_values("wape")
best = overall.iloc[0]
weeks = backtest["week"].drop_duplicates().sort_values()
st.caption(
    f"Top {info['top_products']} products by revenue. Each method forecast one week ahead for "
    f"the {len(weeks)} weeks from {weeks.iloc[0]:%d %b %Y} to {weeks.iloc[-1]:%d %b %Y}, "
    "seeing only the weeks before."
)
st.markdown(
    f"**{METHODS[best['method']]}** misses least overall (WAPE {pct(best['wape'])}), with a bias "
    f"of {pct(best['bias'], signed=True)}"
    + (
        " — it runs low, so orders based on it risk running out."
        if best["bias"] < -0.05
        else " — it runs high, so orders based on it risk overstock."
        if best["bias"] > 0.05
        else "."
    )
)
st.dataframe(
    overall.assign(method=overall["method"].map(METHODS)),
    hide_index=True,
    column_config={
        "method": "Method",
        "wape": st.column_config.NumberColumn("WAPE (lower is better)", format="percent"),
        "bias": st.column_config.NumberColumn("Bias (+ too high, − too low)", format="percent"),
    },
)

# --- Per product -----------------------------------------------------------------------------
method = st.selectbox(
    "Forecast method",
    list(METHODS),
    index=list(METHODS).index(best["method"]),
    format_func=METHODS.get,
)
try:
    card = metrics.product_scorecard(forecasts, method)
except NotImplementedError:
    not_written("product_scorecard")
    st.stop()

ahead = forecasts[(forecasts["kind"] == "next_week") & (forecasts["method"] == method)]
next_week = ahead["week"].iloc[0]
card = card.assign(
    description=card["stock_code"].map(products["description"]),
    next_week=card["stock_code"].map(ahead.set_index("stock_code")["forecast"]),
    status=card["flag"].map(FLAGS),
)
flagged = card[card["flag"].isin(["under-forecast", "over-forecast"])]
st.subheader(f"Products that need a correction: {len(flagged)} of {len(card)}")
st.dataframe(
    card[["stock_code", "description", "status", "bias", "wape", "next_week"]],
    hide_index=True,
    column_config={
        "stock_code": "Code",
        "description": "Product",
        "status": st.column_config.TextColumn(
            "Status", help=f"Flagged when bias is beyond ±{metrics.BIAS_LIMIT:.0%}"
        ),
        "bias": st.column_config.NumberColumn("Bias", format="percent"),
        "wape": st.column_config.NumberColumn("WAPE", format="percent"),
        "next_week": st.column_config.NumberColumn(
            f"Forecast, week of {next_week:%d %b}", format="%.0f"
        ),
    },
)

# --- One product -----------------------------------------------------------------------------
code = st.selectbox(
    "Look at one product",
    card["stock_code"],
    format_func=lambda c: f"{c} · {products.at[c, 'description']}",
)
row = card.set_index("stock_code").loc[code]
history = weekly[
    (weekly["stock_code"] == code) & (weekly["week"] >= weeks.iloc[0] - pd.Timedelta(weeks=16))
]
lines = pd.concat(
    [
        history.assign(series="Actual units").rename(columns={"units": "value"}),
        forecasts[(forecasts["stock_code"] == code) & (forecasts["method"] == method)]
        .assign(series=f"Forecast ({METHODS[method]})")
        .rename(columns={"forecast": "value"}),
    ]
)[["week", "series", "value"]]
chart = (
    alt.Chart(lines)
    .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40))
    .encode(
        x=alt.X("week:T", title=None, axis=alt.Axis(format="%d %b", grid=False)),
        y=alt.Y("value:Q", title="Units per week"),
        color=alt.Color(
            "series:N",
            title=None,
            scale=alt.Scale(range=[BLUE, ORANGE]),
            legend=alt.Legend(orient="top"),
        ),
        tooltip=[
            alt.Tooltip("week:T", format="%d %b %Y", title="Week of"),
            alt.Tooltip("series:N", title="Line"),
            alt.Tooltip("value:Q", format=",.0f", title="Units"),
        ],
    )
    .properties(height=300)
)
st.altair_chart(chart, width="stretch")

units = f"{row['next_week']:,.0f} units"
forecast_next = f"the forecast of {units} for next week"
if row["flag"] == "under-forecast":
    st.warning(
        f"Over the last {int(row['weeks'])} weeks this forecast was {pct(-row['bias'])} too low "
        f"for this product, so treat {forecast_next} as a minimum."
    )
elif row["flag"] == "over-forecast":
    st.warning(
        f"Over the last {int(row['weeks'])} weeks this forecast was {pct(row['bias'])} too high "
        f"for this product, so treat {forecast_next} as a maximum."
    )
elif row["flag"] == "no sales":
    st.info("This product sold nothing in the test weeks, so the forecast cannot be judged.")
else:
    st.success(
        f"No steady bias over the last {int(row['weeks'])} weeks (bias "
        f"{pct(row['bias'], signed=True)}). Next week's forecast: {units}."
    )
