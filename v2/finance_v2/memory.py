"""Bounds for evidence text, plus the v1 footprint we measured.

The figures below were measured on 6 Dec 2026 against this checkout and the
live SEC endpoints. They are constants so the API can report them without
downloading a filing during a request.
"""

from __future__ import annotations

from pathlib import Path

# curl -sL -A "Agent Warren finance-agent research@example.com" \
#   -o /tmp/aapl_facts.json -w "%{size_download}" \
#   https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json
AAPL_COMPANYFACTS_BYTES = 3_859_564

# curl -sL -A "Agent Warren finance-agent research@example.com" \
#   -o /tmp/sec_tickers.json -w "%{size_download}" \
#   https://www.sec.gov/files/company_tickers.json
SEC_TICKER_MAP_BYTES = 791_425

V1_ROUTING_THRESHOLD = 0.53
V1_TOOL_THRESHOLD = 0.65
V1_FACTS_TTL_SECONDS = 15 * 60
V1_TICKER_MAP_TTL_SECONDS = 24 * 60 * 60


def bound_text(value: object, limit: int) -> str:
    text = value if isinstance(value, str) else str(value)
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return text[:limit] + f"\n[truncated {omitted} characters]"


def bound_sections(sections: list[dict], per_section: int, total: int) -> list[dict]:
    """Cap each section, then drop the tail of the lowest-score sections."""
    bounded: list[dict] = []
    used = 0
    ordered = sorted(sections, key=lambda item: float(item.get("probability") or 0), reverse=True)
    for section in ordered:
        if used >= total:
            break
        room = min(per_section, total - used)
        text = bound_text(section.get("raw", ""), room)
        used += len(text)
        bounded.append({**section, "raw": text})
    return bounded


def v1_disk_footprint(repo_root: Path) -> dict:
    """Sizes of the files v1 reads on the request path. Missing files are zero."""
    paths = {
        "ticker_csv": repo_root / "ticker.csv",
        "agents_py": repo_root / "agents.py",
        "sec_edgar_py": repo_root / "sec_edgar.py",
        "main_py": repo_root / "main.py",
    }
    files = {}
    for name, path in paths.items():
        files[name] = path.stat().st_size if path.is_file() else 0
    ticker_rows = 0
    ticker_path = paths["ticker_csv"]
    if ticker_path.is_file():
        # The header is the first line. The file is read in full on every request.
        with ticker_path.open("rb") as handle:
            ticker_rows = max(sum(1 for _ in handle) - 1, 0)
    return {"files": files, "ticker_rows": ticker_rows}
