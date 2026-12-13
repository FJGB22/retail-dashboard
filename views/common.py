"""Pieces every page shares: cached data, the demo-data warning, and the "not written yet" note."""

import pandas as pd
import streamlit as st

from src import data

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 of the chart palette


@st.cache_data
def table(name: str) -> pd.DataFrame:
    # Cached: Streamlit reruns the whole page on every click, and re-reading parquet each time
    # would make every slider move wait for disk.
    return data.load_table(name)


@st.cache_data
def meta() -> dict:
    return data.load_meta()


def header(title: str, question: str) -> dict:
    """Page title, the question the page answers, and a warning when the data is fake."""
    info = meta()
    st.title(title)
    st.markdown(question)
    if info.get("demo_data"):
        st.warning(
            "These tables were exported from made-up demo transactions. "
            "Every number on this page is fake."
        )
    return info


def last_full_month(last_sale: str) -> pd.Timestamp:
    """The newest month the data covers completely. The data stops on 9 Dec 2011, so December
    is partial and would look like a collapse on a KPI card."""
    day = pd.Timestamp(last_sale)
    month = day.to_period("M").to_timestamp()
    if day == (month + pd.offsets.MonthEnd(0)):
        return month
    return month - pd.DateOffset(months=1)


def not_written(function: str) -> None:
    st.info(f"This part appears once `{function}` in `src/metrics.py` is written.")


def pct(value: float | None, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:+.1%}" if signed else f"{value:.1%}"
