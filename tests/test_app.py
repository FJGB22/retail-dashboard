"""Smoke tests: every page runs on the tables in data/ without an error."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import data

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["views/summary.py", "views/customers.py", "views/stock.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    app = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not app.exception, app.exception


def test_every_table_loads():
    for name in data.TABLES:
        assert len(data.load_table(name)) > 0, name


def test_exported_data_is_real():
    # Fails while data/ holds tables exported from scripts/make_demo_data.py.
    # Do not push or deploy while this test fails.
    assert not data.load_meta().get("demo_data"), "data/ was exported from fake demo data"
