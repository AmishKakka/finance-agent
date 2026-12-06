import sys

from finance_v2.config import REPO_ROOT
from finance_v2.memory import (
    AAPL_COMPANYFACTS_BYTES,
    bound_sections,
    bound_text,
    v1_disk_footprint,
)


def test_evidence_is_bounded_by_score():
    sections = [
        {"agent": "low", "probability": 0.1, "raw": "x" * 50},
        {"agent": "high", "probability": 0.9, "raw": "y" * 50},
    ]
    bounded = bound_sections(sections, per_section=40, total=40)
    assert len(bounded) == 1
    assert bounded[0]["agent"] == "high"
    assert "truncated" in bounded[0]["raw"]
    assert len(bound_text("abc", 10)) == 3


def test_v1_ticker_file_is_measured_from_disk():
    footprint = v1_disk_footprint(REPO_ROOT)
    assert footprint["ticker_rows"] > 5000
    assert footprint["files"]["ticker_csv"] > 200_000
    assert AAPL_COMPANYFACTS_BYTES > 3_000_000


def test_importing_tools_does_not_import_yfinance():
    sys.modules.pop("yfinance", None)
    import finance_v2.agents.tools  # noqa: F401

    assert "yfinance" not in sys.modules
