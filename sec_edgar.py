"""SEC EDGAR filings and quarterly XBRL facts.

Yahoo's yfinance filing list is a short set of links. It does not include
the numbers from a 10-Q. EDGAR submissions are the filing index, and the
companyfacts XBRL feed is the official figure for a fiscal quarter.
"""

import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime

SEC_FORM_TYPES = ("10-K", "10-Q", "8-K", "20-F", "6-K", "S-1", "DEF 14A")
USER_AGENT = "Agent Warren finance-agent research@example.com"
TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
TICKER_TTL_SECONDS = 24 * 60 * 60

FACTS_TTL_SECONDS = 15 * 60

# First matching concept wins, so revenue is not reported twice.
INCOME_FACTS = (
    ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenue"),
    ("RevenueFromContractWithCustomerIncludingAssessedTax", "Revenue"),
    ("Revenues", "Revenue"),
    ("SalesRevenueNet", "Revenue"),
    ("CostOfGoodsAndServicesSold", "Cost of sales"),
    ("CostOfRevenue", "Cost of revenue"),
    ("GrossProfit", "Gross profit"),
    ("ResearchAndDevelopmentExpense", "Research and development"),
    ("SellingGeneralAndAdministrativeExpense", "Selling, general and administrative"),
    ("OperatingExpenses", "Operating expenses"),
    ("OperatingIncomeLoss", "Operating income"),
    ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest", "Pretax income"),
    ("IncomeTaxExpenseBenefit", "Income tax"),
    ("NetIncomeLoss", "Net income"),
    ("EarningsPerShareDiluted", "Diluted EPS"),
    ("EarningsPerShareBasic", "Basic EPS"),
)
BALANCE_FACTS = (
    ("Assets", "Total assets"),
    ("AssetsCurrent", "Current assets"),
    ("Liabilities", "Total liabilities"),
    ("LiabilitiesCurrent", "Current liabilities"),
    ("StockholdersEquity", "Stockholders' equity"),
    ("CashAndCashEquivalentsAtCarryingValue", "Cash and cash equivalents"),
    ("LongTermDebtNoncurrent", "Long-term debt"),
    ("LongTermDebt", "Long-term debt"),
    ("ShortTermBorrowings", "Short-term borrowings"),
)
CASH_FACTS = (
    ("NetCashProvidedByUsedInOperatingActivities", "Operating cash flow"),
    ("NetCashProvidedByUsedInInvestingActivities", "Investing cash flow"),
    ("NetCashProvidedByUsedInFinancingActivities", "Financing cash flow"),
    ("PaymentsToAcquirePropertyPlantAndEquipment", "Capital expenditures"),
    ("PaymentsOfDividends", "Dividends paid"),
)
STATEMENT_GROUPS = {
    "income": tuple((concept, label, "duration") for concept, label in INCOME_FACTS),
    "balance": tuple((concept, label, "instant") for concept, label in BALANCE_FACTS),
    "cash": tuple((concept, label, "cash") for concept, label in CASH_FACTS),
}
_BROAD_QUERY = re.compile(
    r"\b(results?|performance|income statement|financials|how did|10[-\s]?[kq]|overview)\b",
    re.IGNORECASE,
)
_NARROW_RULES = (
    (re.compile(r"\bearnings per share\b|\beps\b", re.IGNORECASE), {"Diluted EPS", "Basic EPS"}),
    (re.compile(r"\brevenue\b|\bnet sales\b|\bsales\b", re.IGNORECASE), {"Revenue"}),
    (re.compile(r"\bgross (profit|margin)\b", re.IGNORECASE), {"Gross profit", "Revenue", "Cost of sales", "Cost of revenue"}),
    (re.compile(r"\boperating (income|margin)\b", re.IGNORECASE), {"Operating income"}),
    (re.compile(r"\bnet income\b|\bnet profit\b|\bbottom line\b", re.IGNORECASE), {"Net income"}),
    (re.compile(r"\bresearch\b|\br&d\b", re.IGNORECASE), {"Research and development"}),
    (re.compile(r"\bsg&a\b|selling, general", re.IGNORECASE), {"Selling, general and administrative"}),
    (re.compile(r"\bincome tax\b|\btax rate\b", re.IGNORECASE), {"Income tax"}),
    (re.compile(r"\bcash and cash\b|\bcash position\b", re.IGNORECASE), {"Cash and cash equivalents"}),
    (re.compile(r"\bdebt\b", re.IGNORECASE), {"Long-term debt", "Short-term borrowings"}),
    (re.compile(r"\bassets\b", re.IGNORECASE), {"Total assets", "Current assets"}),
    (re.compile(r"\bliabilities\b", re.IGNORECASE), {"Total liabilities", "Current liabilities"}),
    (re.compile(r"\bequity\b", re.IGNORECASE), {"Stockholders' equity"}),
    (re.compile(r"\boperating cash\b", re.IGNORECASE), {"Operating cash flow"}),
    (re.compile(r"\bfree cash\b|\bcapex\b|capital expenditure", re.IGNORECASE), {"Operating cash flow", "Capital expenditures"}),
    (re.compile(r"\bdividends?\b", re.IGNORECASE), {"Dividends paid"}),
)

_ticker_lock = threading.Lock()
_ticker_cache = {"fetched": 0.0, "by_ticker": {}}
_facts_lock = threading.Lock()
_facts_cache: dict[int, tuple[float, dict]] = {}


def requested_sec_forms(query: str) -> list[str]:
    compact = query.upper().replace(" ", "").replace("-", "")
    found = []
    for form in SEC_FORM_TYPES:
        token = form.replace(" ", "").replace("-", "")
        if token and token in compact:
            found.append(form)
    return found


def requested_period(query: str) -> dict | None:
    """Fiscal year and quarter named in the query. fp/fy follow the company."""
    text = query.upper()
    year_match = re.search(r"\b(?:FY\s?)?(20\d{2})\b", text)
    year = int(year_match.group(1)) if year_match else None
    quarter_match = re.search(r"\bQ([1-4])\b", text)
    quarter = f"Q{quarter_match.group(1)}" if quarter_match else None
    if quarter is None:
        words = (
            (r"\b(?:FIRST|1ST)\s+QUARTER\b", "Q1"),
            (r"\b(?:SECOND|2ND)\s+QUARTER\b", "Q2"),
            (r"\b(?:THIRD|3RD)\s+QUARTER\b", "Q3"),
            (r"\b(?:FOURTH|4TH)\s+QUARTER\b", "Q4"),
        )
        for pattern, label in words:
            if re.search(pattern, text):
                quarter = label
                break
    if quarter is None and re.search(r"\b(?:ANNUAL|FULL[-\s]?YEAR|10[-\s]?K|FISCAL YEAR|FY)\b|\bFY\s?20\d{2}\b", text):
        quarter = "FY"
    if year is None and quarter is None:
        return None
    return {"year": year, "quarter": quarter}


def statement_freq(query: str) -> str:
    period = requested_period(query)
    if period and period.get("quarter") and period["quarter"] != "FY":
        return "quarterly"
    if re.search(r"\bquarters?\b", query, re.IGNORECASE):
        return "quarterly"
    return "yearly"


def edgar_groups(query: str, selected_calls: list[str]) -> list[str]:
    """Statement groups worth an EDGAR call. Empty means do not call EDGAR."""
    groups = []
    if "get_income_stmt" in selected_calls:
        groups.append("income")
    if "get_balance_sheet" in selected_calls:
        groups.append("balance")
    if "get_cashflow" in selected_calls:
        groups.append("cash")
    if groups:
        return groups
    text = query.lower()
    if re.search(r"cash flow|free cash", text):
        return ["cash"]
    if re.search(r"balance sheet|total assets|liabilities|cash position", text):
        return ["balance"]
    if requested_sec_forms(query) or requested_period(query) or re.search(
        r"\b(results?|revenue|income statement|profit|margin|gross)\b", text
    ):
        return ["income"]
    return []


def select_concepts(query: str, groups: list[str]) -> list[tuple[str, str, str]]:
    """Concepts for the chosen statements. A narrow query keeps only the lines it names."""
    pool = []
    for group in groups:
        pool.extend(STATEMENT_GROUPS.get(group, ()))
    if _BROAD_QUERY.search(query):
        return pool
    wanted = set()
    for pattern, labels in _NARROW_RULES:
        if pattern.search(query):
            wanted.update(labels)
    if not wanted:
        return pool
    chosen = [item for item in pool if item[1] in wanted]
    return chosen or pool


def include_prior_period(query: str) -> bool:
    if _BROAD_QUERY.search(query):
        return True
    return bool(re.search(
        r"\b(yoy|year[- ]over[- ]year|compared|comparison|versus|\bvs\b|growth|change)\b",
        query,
        re.IGNORECASE,
    ))


def include_ytd(query: str) -> bool:
    return bool(re.search(
        r"\b(ytd|year[- ]to[- ]date|six[- ]months?|nine[- ]months?|first half)\b",
        query,
        re.IGNORECASE,
    ))


def wants_statement_facts(query: str) -> bool:
    if requested_period(query):
        return True
    compact = query.lower().replace("-", "")
    hints = (
        "result",
        "earning",
        "revenue",
        "income",
        "profit",
        "margin",
        "10q",
        "10k",
        "quarter",
    )
    return any(hint in compact for hint in hints)


def _get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _ticker_map() -> dict[str, dict]:
    now = time.time()
    with _ticker_lock:
        if _ticker_cache["by_ticker"] and now - _ticker_cache["fetched"] < TICKER_TTL_SECONDS:
            return _ticker_cache["by_ticker"]
    payload = _get_json(TICKER_URL)
    mapping = {}
    for item in payload.values():
        if not isinstance(item, dict) or not item.get("ticker"):
            continue
        mapping[str(item["ticker"]).upper()] = {
            "cik": int(item["cik_str"]),
            "title": item.get("title") or "",
        }
    with _ticker_lock:
        _ticker_cache["by_ticker"] = mapping
        _ticker_cache["fetched"] = now
    return mapping


def _period_days(start, end) -> int | None:
    try:
        opened = datetime.strptime(str(start), "%Y-%m-%d")
        closed = datetime.strptime(str(end), "%Y-%m-%d")
    except (TypeError, ValueError):
        return None
    return (closed - opened).days


def _is_quarter_span(days: int | None) -> bool:
    return days is not None and 75 <= days <= 105


def _is_year_span(days: int | None) -> bool:
    return days is not None and 330 <= days <= 380


def _is_ytd_span(days: int | None, quarter: str) -> bool:
    targets = {"Q2": 181, "Q3": 273}
    target = targets.get(quarter)
    if days is None or target is None:
        return False
    return abs(days - target) <= 25


def _fact_entries(facts: dict, concept: str) -> list[dict]:
    node = (facts.get("facts") or {}).get("us-gaap", {}).get(concept) or {}
    units = node.get("units") or {}
    entries = []
    for unit, rows in units.items():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict):
                item = dict(row)
                item["unit"] = unit
                entries.append(item)
    return entries


def _preferred_unit(entries: list[dict], concept: str) -> str | None:
    units = {entry.get("unit") for entry in entries}
    if "EPS" in concept:
        for unit in ("USD/shares", "USD"):
            if unit in units:
                return unit
    for unit in ("USD", "USD/shares", "shares"):
        if unit in units:
            return unit
    return next(iter(units), None)


def _matching_entries(entries: list[dict], year: int | None, quarter: str, span: str) -> list[dict]:
    matched = []
    for entry in entries:
        fp = entry.get("fp")
        if quarter == "FY":
            if fp != "FY":
                continue
        elif fp != quarter:
            continue
        if year is not None and entry.get("fy") != year:
            continue
        form = str(entry.get("form") or "")
        if form not in ("10-Q", "10-K", "10-Q/A", "10-K/A"):
            continue
        days = _period_days(entry.get("start"), entry.get("end"))
        if span == "instant":
            if days is not None and days > 5:
                continue
        elif span == "quarter" and not _is_quarter_span(days):
            continue
        elif span == "year" and not _is_year_span(days):
            continue
        elif span == "ytd" and not _is_ytd_span(days, quarter):
            continue
        elif span not in ("instant", "quarter", "year", "ytd"):
            continue
        matched.append(entry)
    # The same filing repeats the prior-year column under the current fy/fp.
    # The current quarter is the one with the latest period end.
    matched.sort(
        key=lambda entry: (str(entry.get("end") or ""), str(entry.get("filed") or "")),
        reverse=True,
    )
    return matched


def _format_value(value, unit: str) -> str:
    if not isinstance(value, (int, float)):
        return f"{value} {unit}".strip()
    if unit == "USD" and abs(value) >= 1_000_000_000:
        return f"{value:.0f} USD ({value / 1_000_000_000:.3f} billion)"
    if unit == "USD" and abs(value) >= 1_000_000:
        return f"{value:.0f} USD ({value / 1_000_000:.3f} million)"
    if unit == "USD/shares":
        return f"{value:.4f} USD per share"
    if isinstance(value, float) and value.is_integer():
        return f"{value:.0f} {unit}"
    return f"{value} {unit}"


def _line_for(entries: list[dict], year: int | None, quarter: str, span: str, label: str) -> str | None:
    unit = _preferred_unit(entries, label)
    scoped = [entry for entry in entries if unit is None or entry.get("unit") == unit]
    found = _matching_entries(scoped, year, quarter, span)
    if not found:
        return None
    entry = found[0]
    return (
        f"{label}: {_format_value(entry.get('val'), entry.get('unit') or '')} "
        f"[{entry.get('form')} filed {entry.get('filed')}, "
        f"{entry.get('start')} to {entry.get('end')}]"
    )


def _available_periods(entries: list[dict]) -> list[str]:
    seen = set()
    rows = []
    for entry in entries:
        days = _period_days(entry.get("start"), entry.get("end"))
        fp = entry.get("fp")
        if fp in ("Q1", "Q2", "Q3", "Q4") and not _is_quarter_span(days):
            continue
        if fp == "FY" and not _is_year_span(days):
            continue
        key = (entry.get("fy"), fp, entry.get("end"), entry.get("form"))
        if key in seen or not entry.get("fy") or not fp:
            continue
        seen.add(key)
        rows.append(entry)
    rows.sort(key=lambda entry: str(entry.get("end") or ""), reverse=True)
    lines = []
    for entry in rows[:16]:
        lines.append(
            f"FY{entry.get('fy')} {entry.get('fp')} ended {entry.get('end')} "
            f"({entry.get('form')}, filed {entry.get('filed')})"
        )
    return lines


def _concept_line(facts: dict, concept: str, label: str, kind: str, year, quarter: str, span: str) -> str | None:
    entries = _fact_entries(facts, concept)
    if not entries:
        return None
    if kind == "instant":
        return _line_for(entries, year, quarter, "instant", label)
    line = _line_for(entries, year, quarter, span, label)
    if line or kind != "cash" or span != "quarter":
        return line
    ytd_line = _line_for(entries, year, quarter, "ytd", label)
    if not ytd_line:
        return None
    return "Year-to-date " + ytd_line


def _section_lines(facts: dict, concepts, year, quarter: str, span: str) -> list[str]:
    lines = []
    seen = set()
    for concept, label, kind in concepts:
        if label in seen:
            continue
        line = _concept_line(facts, concept, label, kind, year, quarter, span)
        if not line:
            continue
        lines.append(line)
        seen.add(label)
    return lines


def _facts_text(
    facts: dict,
    period: dict | None,
    concepts: list[tuple[str, str, str]],
    with_prior: bool,
    with_ytd: bool,
) -> tuple[str, bool]:
    entity = facts.get("entityName") or "the company"
    lines = [
        "Source: SEC EDGAR XBRL companyfacts. These are the official filing figures.",
        "fp and fy are the company's fiscal period, not the calendar quarter.",
        f"Company: {entity}.",
        "Lines below are the ones selected for this query.",
    ]
    quarter = (period or {}).get("quarter")
    year = (period or {}).get("year")
    if not quarter:
        quarter = "FY"
    span = "year" if quarter == "FY" else "quarter"
    if year is None:
        for concept, label, kind in concepts:
            probe_span = "instant" if kind == "instant" else span
            found = _matching_entries(_fact_entries(facts, concept), None, quarter, probe_span)
            if found and found[0].get("fy"):
                year = found[0].get("fy")
                break
    period_label = f"FY{year} {quarter}" if year else f"the latest filed {quarter}"
    lines.append(f"Requested period: {period_label}.")
    section = _section_lines(facts, concepts, year, quarter, span)
    if section:
        heading = "At period end:" if all(kind == "instant" for _, _, kind in concepts) else (
            "Three-month quarter:" if span == "quarter" else "Full fiscal year:"
        )
        lines.append(heading)
        lines.extend(f"- {line}" for line in section)
        if with_prior and year is not None and span == "quarter":
            prior = _section_lines(facts, concepts, year - 1, quarter, span)
            if prior:
                lines.append(f"Same fiscal quarter one year earlier (FY{year - 1} {quarter}):")
                lines.extend(f"- {line}" for line in prior)
        if with_ytd and year is not None and quarter in ("Q2", "Q3"):
            duration_concepts = [item for item in concepts if item[2] != "instant"]
            ytd = _section_lines(facts, [(c, label, "duration") for c, label, _kind in duration_concepts], year, quarter, "ytd")
            if ytd:
                lines.append("Year-to-date through this quarter. These are not the three-month results:")
                lines.extend(f"- {line}" for line in ytd)
    else:
        lines.append(f"No XBRL facts matched {period_label} for the selected lines.")
        sample = []
        for concept, _label, _kind in concepts:
            sample = _fact_entries(facts, concept)
            if sample:
                break
        listed = _available_periods(sample)
        if listed:
            lines.append("Fiscal periods that are present:")
            lines.extend(f"- {item}" for item in listed[:8])
    lines.append("Do not replace this period with a different fiscal year or with a full-year total.")
    return "\n".join(lines), bool(section)


def _at(rows, index) -> str:
    if not isinstance(rows, list) or index >= len(rows):
        return ""
    return str(rows[index] or "")


def _filing_rows(cik: int, recent: dict, forms: list[str], limit: int = 12) -> list[dict]:
    count = len(recent.get("form") or [])
    rows = []
    wanted = {form.upper() for form in forms} if forms else None
    for index in range(count):
        form = _at(recent.get("form"), index)
        base_form = form.replace("/A", "")
        if wanted is not None and base_form.upper() not in wanted and form.upper() not in wanted:
            continue
        if wanted is None and base_form not in SEC_FORM_TYPES:
            continue
        accession = _at(recent.get("accessionNumber"), index)
        document = _at(recent.get("primaryDocument"), index)
        filed = _at(recent.get("filingDate"), index)
        report_date = _at(recent.get("reportDate"), index)
        description = _at(recent.get("primaryDocDescription"), index)
        title = description or f"{form} for period ended {report_date}".strip()
        url = ""
        if accession and document:
            url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                f"{accession.replace('-', '')}/{document}"
            )
        rows.append({
            "date": filed,
            "type": form,
            "title": title,
            "edgarUrl": url,
            "reportDate": report_date,
            "exhibits": [],
        })
        if len(rows) >= limit:
            break
    return rows


def _companyfacts(cik: int) -> tuple[dict, bool]:
    now = time.time()
    with _facts_lock:
        cached = _facts_cache.get(cik)
        if cached and now - cached[0] < FACTS_TTL_SECONDS:
            return cached[1], True
    payload = _get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    with _facts_lock:
        _facts_cache[cik] = (now, payload)
    return payload, False


def fetch_statement_facts(ticker: str, query: str, groups: list[str]) -> dict:
    """One companyfacts read for the statement lines this query needs.

    The submissions index is requested only when the query names a form.
    Repeated reads for the same company reuse a short in-memory cache.
    """
    symbol = (ticker or "").strip().upper()
    concepts = select_concepts(query, groups)
    labels = []
    for _concept, label, _kind in concepts:
        if label not in labels:
            labels.append(label)
    period = requested_period(query)
    forms = requested_sec_forms(query)
    try:
        company = _ticker_map().get(symbol)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {
            "filings": [],
            "facts_text": "",
            "matched": False,
            "labels": labels,
            "cached": False,
            "error": f"EDGAR ticker list failed: {type(exc).__name__}: {exc}",
        }
    if not company:
        return {
            "filings": [],
            "facts_text": "",
            "matched": False,
            "labels": labels,
            "cached": False,
            "error": f"No SEC CIK for {symbol}.",
        }
    cik = company["cik"]
    filings = []
    facts_error = ""
    if forms:
        try:
            submissions = _get_json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            recent = (submissions.get("filings") or {}).get("recent") or {}
            filings = _filing_rows(cik, recent, forms, limit=3)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            facts_error = f"EDGAR submissions failed: {type(exc).__name__}: {exc}"
    try:
        facts, cached = _companyfacts(cik)
        facts_text, matched = _facts_text(
            facts,
            period,
            concepts,
            include_prior_period(query),
            include_ytd(query),
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        cached = False
        matched = False
        facts_text = ""
        facts_error = f"EDGAR companyfacts failed: {type(exc).__name__}: {exc}"
    if filings:
        index = "Matching EDGAR filings:\n" + "\n".join(
            f"{row.get('date')} {row.get('type')}: {row.get('title')} {row.get('edgarUrl')}"
            for row in filings
        )
        facts_text = f"{index}\n\n{facts_text}".strip()
    return {
        "filings": filings,
        "facts_text": facts_text,
        "matched": matched,
        "labels": labels,
        "cached": cached,
        "error": facts_error,
        "cik": cik,
        "title": company.get("title") or symbol,
        "period": period,
    }
