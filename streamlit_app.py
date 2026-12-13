"""Entry point: `streamlit run streamlit_app.py`. Streamlit Community Cloud looks for this name."""

import streamlit as st

st.set_page_config(page_title="Retail decisions dashboard", layout="wide")

pages = [
    st.Page("views/summary.py", title="Summary", default=True),
    st.Page("views/customers.py", title="Customers to contact"),
    st.Page("views/stock.py", title="Stock forecasts"),
]
st.navigation(pages).run()
