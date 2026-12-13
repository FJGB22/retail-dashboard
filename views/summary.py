import altair as alt
import pandas as pd
import streamlit as st

from src import metrics
from views.common import BLUE, header, last_full_month, not_written, pct, table

info = header(
    "Summary",
    "How is the shop doing, which customers carry the revenue, and do new customers come back?",
)

monthly = table("monthly_revenue")
month = last_full_month(info["last_sale"])
st.caption(
    f"Data: {info['first_sale']} to {info['last_sale']}, {info['clean_rows']:,} clean sales lines. "
    f"Cards show {month:%B %Y}, the last full month."
)

# --- KPI cards -------------------------------------------------------------------------------
k = metrics.kpi_change(monthly, month)
previous = (month - pd.DateOffset(months=1)).strftime("%b")
cols = st.columns(3)
for col, (key, label, fmt) in zip(
    cols,
    [
        ("revenue", "Revenue", "£{:,.0f}"),
        ("orders", "Orders", "{:,.0f}"),
        ("customers", "Customers with an ID", "{:,.0f}"),
    ],
    strict=True,
):
    kpi = k[key]
    col.metric(
        label,
        fmt.format(kpi["value"]),
        delta=None
        if kpi["vs_previous_month"] is None
        else f"{pct(kpi['vs_previous_month'], signed=True)} vs {previous}",
        help=f"Against {month - pd.DateOffset(years=1):%B %Y}: "
        f"{pct(kpi['vs_last_year'], signed=True)}",
        border=True,
    )

# --- Monthly revenue -------------------------------------------------------------------------
st.subheader("Revenue per month")
full = monthly[monthly["month"] <= month]
chart = (
    alt.Chart(full)
    .mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    .encode(
        # Ordinal months give each bar a full-width slot; a time axis draws hairline bars.
        x=alt.X(
            "yearmonth(month):O",
            title=None,
            axis=alt.Axis(format="%b %y", labelAngle=0, labelOverlap=True),
        ),
        y=alt.Y("revenue:Q", title="Revenue (£)", axis=alt.Axis(format="~s")),
        tooltip=[
            alt.Tooltip("month:T", format="%B %Y", title="Month"),
            alt.Tooltip("revenue:Q", format=",.0f", title="Revenue (£)"),
            alt.Tooltip("orders:Q", format=",", title="Orders"),
        ],
    )
    .properties(height=280)
)
st.altair_chart(chart, width="stretch")
st.caption(f"{info['last_sale'][:7]} is left out: the data stops partway through that month.")

# --- RFM segments ----------------------------------------------------------------------------
st.subheader("Who brings in the revenue")
rfm = table("rfm_segments")
seg = (
    rfm.groupby("segment")
    .agg(customers=("customer_id", "count"), revenue=("monetary", "sum"))
    .sort_values("revenue", ascending=False)
)
seg["share_of_customers"] = seg["customers"] / seg["customers"].sum()
seg["share_of_revenue"] = seg["revenue"] / seg["revenue"].sum()
top = seg.iloc[0]
st.markdown(
    f"**{seg.index[0].replace('_', ' ').capitalize()}** customers are "
    f"{pct(top['share_of_customers'])} of the customer base and bring in "
    f"{pct(top['share_of_revenue'])} of the revenue from known customers."
)
st.dataframe(
    seg.reset_index(),
    hide_index=True,
    column_config={
        "segment": "Segment",
        "customers": st.column_config.NumberColumn("Customers", format="%d"),
        "revenue": st.column_config.NumberColumn("Revenue (£)", format="%.0f"),
        "share_of_customers": st.column_config.NumberColumn("Share of customers", format="percent"),
        "share_of_revenue": st.column_config.ProgressColumn(
            "Share of revenue", format="percent", min_value=0.0, max_value=1.0
        ),
    },
)

# --- Cohorts ---------------------------------------------------------------------------------
st.subheader("Do new customers come back?")
st.markdown(
    "Each row is the month a group of customers first bought. Each cell is the share of that "
    "group who bought again that many months later."
)
try:
    # The partial last month would make the newest diagonal look like people left, so the
    # grid stops at the last full month, like the KPI cards.
    grid = metrics.cohort_matrix(table("cohort_retention"), month)
except NotImplementedError:
    not_written("cohort_matrix")
else:
    shown = grid.loc[:, [c for c in grid.columns if 1 <= c <= 12]]
    long = (
        shown.reset_index()
        .melt(id_vars="cohort_month", var_name="months_later", value_name="retention")
        .dropna()
    )
    heat = (
        alt.Chart(long)
        .mark_rect(stroke="white", strokeWidth=2)
        .encode(
            x=alt.X(
                "months_later:O", title="Months after first purchase", axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(
                "cohort_month:O", title=None, timeUnit="yearmonth", axis=alt.Axis(format="%b %Y")
            ),
            color=alt.Color(
                "retention:Q",
                title="Came back",
                scale=alt.Scale(range=["#cce3fd", "#0e3d7e"], domain=[0, 0.5], clamp=True),
                legend=alt.Legend(format="%"),
            ),
            tooltip=[
                alt.Tooltip("cohort_month:T", format="%B %Y", title="First bought"),
                alt.Tooltip("months_later:O", title="Months later"),
                alt.Tooltip("retention:Q", format=".1%", title="Came back"),
            ],
        )
        .properties(height=520)
    )
    st.altair_chart(heat, width="stretch")
    next_month = grid[1].dropna()
    st.caption(
        f"Median share back the next month: {pct(next_month.median())}. "
        "The first cohort looks loyal only because the data starts that month: long-standing "
        "customers show up there as new."
    )
