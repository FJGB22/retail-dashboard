import pandas as pd
import streamlit as st

from src import metrics
from views.common import header, not_written, pct, table

info = header(
    "Customers to contact",
    "The retention team can only call so many people a week. Who should be on the list?",
)

scores = table("churn_scores")
segments = table("rfm_segments")[["customer_id", "segment"]]
latest = scores[scores["cutoff"] == pd.Timestamp(info["latest_cutoff"])].merge(
    segments, on="customer_id", how="left"
)
test = scores[scores["cutoff"] == pd.Timestamp(info["test_cutoff"])]

st.caption(
    f"Scored on {info['latest_cutoff']}, the day after the data ends, for the "
    f"{len(latest):,} customers who bought in the 180 days before. "
    "Risk = chance of buying nothing in the next 90 days, from the logistic regression in "
    "customer-churn-model."
)

# Controls sit in one row above the results, so every number below follows them.
left, right = st.columns([2, 3])
n = left.number_input(
    "Customers the team can contact",
    min_value=1,
    max_value=len(latest),
    value=min(100, len(latest)),
    step=10,
)
rank_by = right.radio(
    "Put first", list(metrics.RANKINGS), format_func=metrics.RANKINGS.get, horizontal=True
)

try:
    picked = metrics.contact_list(latest, int(n), rank_by)
except NotImplementedError:
    not_written("contact_list")
    st.stop()

st.subheader(f"This week's list: {len(picked):,} customers")
shown = picked[
    ["rank", "customer_id", "segment", "risk", "revenue_12m", "recency_days", "orders", "priority"]
]
st.dataframe(
    shown,
    hide_index=True,
    column_config={
        "rank": st.column_config.NumberColumn("#", format="%d"),
        "customer_id": "Customer",
        "segment": "RFM segment",
        "risk": st.column_config.ProgressColumn(
            "Churn risk", format="percent", min_value=0.0, max_value=1.0
        ),
        "revenue_12m": st.column_config.NumberColumn("Spent, last 12 months (£)", format="%.0f"),
        "recency_days": st.column_config.NumberColumn("Days since last order", format="%d"),
        "orders": st.column_config.NumberColumn("Orders so far", format="%d"),
        "priority": st.column_config.NumberColumn(
            "Priority score",
            format="%.0f",
            help="Risk x 12-month revenue. A ranking score, not money at risk: the model's "
            "risks run high, so this overstates any £ figure.",
        ),
    },
)
st.download_button(
    "Download the list (CSV)",
    shown.to_csv(index=False).encode("utf-8"),
    file_name="customers_to_contact.csv",
    mime="text/csv",
)

# --- Would it have worked? -------------------------------------------------------------------
st.subheader("Would a list like this have worked before?")
share = len(picked) / len(latest)
n_test = max(1, round(share * len(test)))
st.markdown(
    f"On {info['test_cutoff']} we know what happened next. A list of the same size there "
    f"({pct(share)} of active customers, {n_test:,} people) would have done this:"
)
results = {key: metrics.catch_rate(test, n_test, key) for key in metrics.RANKINGS}
compare = pd.DataFrame(
    {
        "Ranking": [metrics.RANKINGS[k] for k in results],
        "Churners on the list": [r["churners_found"] for r in results.values()],
        "List members who churned": [r["precision"] for r in results.values()],
        "Churners' revenue covered": [r["churned_revenue_covered"] for r in results.values()],
    }
)
st.dataframe(
    compare,
    hide_index=True,
    column_config={
        c: st.column_config.NumberColumn(c, format="percent") for c in compare.columns[1:]
    },
)
p, r = results["priority"], results["risk"]
if (
    r["churners_found"] > p["churners_found"]
    and p["churned_revenue_covered"] > r["churned_revenue_covered"]
):
    st.markdown(
        f"Ranking by risk alone finds more of the people who leave ({pct(r['churners_found'])} "
        f"against {pct(p['churners_found'])}), but adding revenue covers more of the money they "
        f"take with them ({pct(p['churned_revenue_covered'])} against "
        f"{pct(r['churned_revenue_covered'])}). If calls are about keeping revenue, "
        "rank by priority."
    )
st.caption(
    f"Base rate: {pct(info['test_churn_rate'])} of active customers churned after "
    f"{info['test_cutoff']}; the model's average risk was {pct(info['test_mean_risk'])}, so read "
    f"risks as a ranking, not exact chances. Test ROC-AUC {info['test_roc_auc']:.3f}."
)
