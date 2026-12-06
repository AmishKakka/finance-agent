# Agent Warren v2

v2 is a parallel package in `v2/`. v1 stays the running app (`uvicorn main:app`). This document is the design. The code under `v2/finance_v2` is a starter that routes, fans out, writes a bounded note, and serves the KiteBrief contract without API keys.

Checked against `google-adk==2.15.1` (December 2026). ExperimentFlow and KiteBrief were read and not modified.

## Goals

1. Route a company question to more than one specialist, with a recorded reason, and fall back to a general note when nothing clears the bar.
2. Keep the request-path heap bounded: no full SEC companyfacts document resident, no ticker table re-read, no specialist library imported until a live tool actually runs.
3. Give KiteBrief a research call for the symbol open on Kite or TradingView, with a schema, auth, and cache the extension can already speak.

## What v1 does

A question and an optional NASDAQ ticker enter `POST /research`. One process-wide LangGraph run does three things:

1. The supervisor asks TypeSafe Jev five yes/no questions (news, statements, outlook, sector, general) and keeps every agent whose score is at least 0.53. If none qualify, it forces GeneralAgent.
2. LangGraph `Send` runs the selected agents. Financial and outlook agents ask Jev a second time and only call a yfinance method at 0.65 or above. Statement questions may then pull SEC EDGAR companyfacts.
3. One Gemini call writes the note from the concatenated evidence. The HTTP response is newline-delimited JSON.

```32:33:agents.py
ROUTING_THRESHOLD = 0.53
TOOL_THRESHOLD = 0.65
```

```191:197:agents.py
    def __init__(self):
        gemini_key = os.getenv("GEMINI_API_KEY") or ""
        jev_key = os.getenv("JEV_API_KEY") or ""
        tavily_key = os.getenv("TAVILY_API_KEY") or ""
        self.llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", api_key=gemini_key)
        self.tavily = TavilyClient(tavily_key)
        self.supervisor = TypeSafeClassifier(api_key=jev_key)
```

The model clients are already shared. v2 does not "fix" per-agent model duplication, because v1 does not have that bug. The cost is elsewhere.

## v1 assessment

### Routing

The supervisor is a multi-label scorer with a fixed threshold and a general fallback. That shape is right and v2 keeps it. The gaps:

- Every decision is a live Jev call, including "what does this company do?", which is a lexical question. There is no cheap first stage and no recorded case file, so a threshold change cannot be scored.
- The second Jev call inside FinancialStmtAgent and OutlookAgent repeats the same idea at tool granularity. A quarter in the query is already detectable with a regular expression (`statement_freq` in `sec_edgar.py`). Paying a model to decide `get_income_stmt` versus `get_cashflow` is the expensive part of a request that has not fetched data yet.
- General sits in the same candidate set as the specialists. A vague question correctly falls back to it. A specific question can still run it beside a specialist when both scores clear 0.53, and the controller then spends context on a profile the user did not ask for.
- There is no dependency check. FinancialStmtAgent with an empty ticker returns a section and, as written, labels that section `OutlookAgent`.

```364:378:agents.py
        if state["tickerName"] == "":
            emit({
                "type": "trace",
                "agent": "FinancialStmtAgent",
                "status": "error",
                "message": "No ticker was provided, so no statements were fetched.",
            })
            return {
                "completedSections": [{
                    "agent": "OutlookAgent",
                    "probability": state["agentsProb"]["need_outlook"],
                    "raw": "No outlook around this company found",
                }]
            }
```

- Routing scores are streamed to the UI and logged with `logging.info`, then discarded. Nothing in the repo replays them.

KiteBrief's `JevProbabilisticRouter` is the better version of this pattern: multi-label probabilities, a 0.55 cutoff, a deterministic fallback when the key is missing or the call fails, and an advice-seeking flag that does not pretend to be a specialist. v2 follows that shape and moves the model to the uncertain band only.

### Memory

Measured on 6 December 2026:

| Object | Size | Where it lives in v1 |
| --- | ---: | --- |
| `ticker.csv` | 252,300 bytes, 5,289 symbols | Re-read with Polars on every `/research` and `/suggestions` |
| SEC `company_tickers.json` | 791,425 bytes | One process-wide map, 24 hour TTL |
| Apple companyfacts (`CIK0000320193`) | 3,859,564 bytes | Cached whole, per CIK, 15 minute TTL |

The companyfacts figure is the response body of `https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json` with the User-Agent v1 already sends. One issuer is about 3.9 MB of JSON. Twenty issuers in one process are on the order of 80 MB before Python object overhead, and the cache does not evict:

```513:522:sec_edgar.py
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
```

A stale entry stays until that same CIK is fetched again. A CIK that is never repeated stays for the life of the process. There is no entry cap and no byte cap.

Other request-path costs, from the code rather than from a live v1 process (LangChain, LangGraph, yfinance, and Polars are not installed in the environment that produced this doc):

- `agents.py` imports LangGraph, LangChain, yfinance, NumPy, Polars, and Tavily at import time. A sector question pays for the statement stack.
- yfinance frames are stored with `str(result)` inside graph state, then concatenated into one prompt. Nothing truncates them.
- `GeneralAgent` pulls the full `.info` dict and then keeps six fields.
- The streaming handler accumulates the whole note in `report_text` while also yielding chunks. That part is small next to a companyfacts document.
- The compiled graph holds every agent callable for the process lifetime. That is cheap compared with the data those callables pull. The expensive mistake is caching the raw filing, not registering the node.

v2's own import cost, one Python 3.12 process, `VmRSS` immediately after import:

| Import | Resident | Delta from a bare interpreter (9.5 MB) |
| --- | ---: | ---: |
| `finance_v2.routing` | 21 MB | 11 MB. No ADK. |
| `finance_v2.api.server` | 93 MB | 83 MB. ADK 2.15.1, FastAPI, google-genai. |

These are single-process figures after import, not a load test. The routing package stays small on purpose. The API process pays for ADK once, not once per specialist.

## What v2 takes from the other two repos

ExperimentFlow is a planner, a validator, and an executor. The planner reads a YAML run shape. The validator records every correction it makes. The executor writes a run with params, a config snapshot, and metrics. v2 uses that split for routing: the cheap scorer plans, the dependency pass validates and records corrections, the ADK workflow executes. The run record is a JSONL object with those three fields. MLflow is the wrong weight for a request path, so it is not a dependency. The YAML file (`v2/config.yaml`) holds thresholds, cache bounds, and model names. Keys stay in the environment.

KiteBrief already has the sidebar contract v2 needs to meet:

- `POST /api/brief` and `POST /api/followup` return `{ok: true, data}` or `{ok: false, error: {code, message, retryAfterSec?}}`.
- The extension tries `/api/brief`, then `/api/research-brief`, then `/api/research`, and sends `X-Firebase-AppCheck`.
- Briefs are cached for six hours under `{EXCHANGE}_{TICKER}`, with fresh, stale, and miss, and with one in-flight producer per key.
- Follow-up routing has a deterministic fallback and an advice-seeking flag. The three context slices are `fundamentals`, `news_filings`, and `valuepickr_debate`.
- The panel never reads holdings, orders, or credentials. v2 does not ask for them.

ValuePickr debate, IndianAPI fundamentals, and SEBI copy-checking stay in KiteBrief. v2 does not reimplement them. A brief from v2 leaves `fundamentals` null and sets `dataCompleteness` to `PARTIAL_NO_FUNDAMENTALS`.

## Architecture

```mermaid
flowchart LR
  subgraph kite [KiteBrief]
    Ext[Chrome side panel]
    Proxy[KiteBrief backend<br/>App Check and rate limit]
  end
  subgraph v2 [finance-agent v2]
    API[FastAPI]
    Cache[TTL cache<br/>entry and byte caps]
    Router[Cheap router]
    WF[ADK Workflow]
    Tools[Offline or live tools]
  end
  Ext -->|App Check| Proxy
  Proxy -->|Bearer service key| API
  Ext -.->|dev only, API URL override| API
  API --> Cache
  Cache --> Router
  Router --> WF
  WF --> Tools
```

The extension should keep calling KiteBrief. KiteBrief verifies App Check, then calls v2 with `Authorization: Bearer`. v2 does not verify Firebase tokens. Binding v2 to `127.0.0.1` is the default. Pointing the extension straight at a public v2 origin skips the check KiteBrief already built.

```mermaid
flowchart TD
  Q[Query and symbol] --> Lex[Lexical patterns]
  Q --> Emb[Hashed token embedding]
  Lex --> Blend[Blend]
  Emb --> Blend
  Blend --> Gate{Any label at or above 0.55?}
  Gate -->|yes| Dep[Dependency pass]
  Gate -->|no, top score in 0.35 to 0.55, model configured| LLM[ADK LlmClassifier<br/>one Binary question per specialist]
  Gate -->|no, and no model or score below 0.35| Dep
  LLM --> Dep
  Dep --> Log[JSONL run record]
  Log --> Fan[Fan-out]
```

```mermaid
flowchart TD
  START([START]) --> Route[route]
  Route --> Dispatch[dispatch<br/>rerun_on_resume]
  Dispatch --> News[news_agent]
  Dispatch --> Fin[financials_agent]
  Dispatch --> Out[outlook_agent]
  Dispatch --> Sec[sector_agent]
  Dispatch --> Gen[general_agent]
  News --> Join[gather results]
  Fin --> Join
  Out --> Join
  Sec --> Join
  Gen --> Join
  Join --> Note[bounded note]
  Note --> Writer[optional report_writer]
```

Only the selected specialists are started. The diagram shows the catalog, not a promise that all five run. `report_writer` runs only when a Gemini key is set, or when a test installs a stand-in. If it fails, the draft note is the response.

## Routing

Five labels, the same jobs as v1: `news`, `financials`, `outlook`, `sector`, `general`.

Each label has a description and a list of weighted regular expressions. Matching weights stack with `1 - product(1 - w)`, so two medium cues can clear the bar and a single weak cue cannot. The select threshold is 0.55, the same cutoff KiteBrief uses for a Noul. v1's 0.53 is close enough that this is not a behavior change for a confident question. It is a change for a weak one.

The embedding is a 256-dimension signed feature hash of the tokens, cosine-compared with the label description. It does not download a model. It can confirm a label whose lexical score sits in `[0.35, 0.55)` when the cosine is at least 0.72. It cannot select a label the patterns scored below 0.35, and it cannot add a label the patterns already cleared. Hash collisions are why that second rule exists.

The LLM fallback is `google.adk.labs.classifiers.LlmClassifier`, one `Binary` question per specialist, built only when `GEMINI_API_KEY` is set. ADK's `ClassifierNode` is the wrong tool here: in 2.15.1 it emits one Choice or one boolean, and this router is multi-label. The classifier is also marked experimental. The adapter in `v2/finance_v2/routing/llm_fallback.py` calls `classify()` and reads `BinaryAnswer.probability`. A failed call keeps the cheap decision and records the correction. Jev is not called. KiteBrief already has a Jev client; a second HTTP client in this process is optional later, behind the same `classify_agents` protocol.

The dependency pass is the validator:

- `financials` and `outlook` are dropped when the ticker is empty. The correction is stored as `dropped financials: symbol required`.
- If nothing remains, `general` is selected and `fallback` is true.
- At most four labels run, highest score first.
- The tool plan is part of the decision. `financials` includes `edgar_facts` only when the query names a quarter, a filing, or results. That replaces the second Jev call.
- Advice-seeking language sets a flag and does not add a specialist. The regex matches "should I buy", "target price", "stop loss", and the same family KiteBrief uses. A research question that only says "price target" stays on `outlook`. The note adds a refusal sentence when the flag is set.

Every decision is appended as JSONL when `ROUTING_LOG_PATH` is set, and kept in memory either way. The record has `params`, `metrics` (confidence, selected count, fallback, latency), and `config` with the thresholds. Secrets are not in the snapshot. `llm_configured` is a boolean.

`/health` reports the v1 file sizes and the two SEC payload sizes above, plus the live cache stats.

## Memory strategy

| Choice | What it saves | What it costs |
| --- | --- | --- |
| Offline tools by default. Live yfinance, Tavily, and EDGAR import inside the method. | The API process does not import yfinance to answer a test or a dev brief. | The first live call pays the import. Live mode is off until `tools: live` in `v2/config.yaml`. |
| One ADK runner and one model name for the process. `LLMRegistry.resolve` is cached. Specialists are function nodes, not `LlmAgent`s. | The 83 MB ADK import happens once. A specialist does not construct a Gemini client. | The runner is shared. Runs are serialized by an asyncio lock so two briefs cannot both hold evidence. Scale by process, not by concurrent heaps in one process. |
| Session created per request and deleted in a `finally`. | Evidence does not accumulate in `InMemorySessionService`. | A dropped connection still deletes the session. There is no resume in the starter. |
| Evidence capped at 4,000 characters per section and 12,000 overall, highest score kept. | A statement dump cannot become the prompt. | A live 10-Q extract can lose lines. The tool plan already limits which lines are requested. |
| Brief cache: 64 entries, 8 MB, 6 hour TTL, stale served if a refresh throws, one producer per key. Follow-ups: same caps, 30 minute TTL. An oversize value is refused. | Repeating the open symbol does not re-run the workflow. A stale note is possible during an upstream failure. | Under the cap, expired entries stay so the stale fallback has something to serve. They go first when the cap is hit. |
| Do not cache raw companyfacts. A future live EDGAR call should cache the extracted text the tool already returns. | Avoids the 3.9 MB-per-issuer resident document. | A repeat filing question re-fetches until that extracted-text cache exists. The starter's offline tools do not fetch. |
| Do not load `ticker.csv` on the request path. | Drops a Polars frame of 5,289 symbols per call. Kite symbols are not in that file. | v2 does not reject an unknown NASDAQ symbol. The symbol check is a character class, not a membership test. |

The lock is the tradeoff to be explicit about. KiteBrief coalesces concurrent misses for one key, and v2 does that too, but the workflow itself runs one at a time. Two different symbols queue. That keeps a single evidence buffer. It is the wrong shape for a busy public API and the right shape for a sidebar that opens one symbol.

`max_concurrency=1` on the ADK `Workflow` only limits graph-scheduled nodes. Dynamic `ctx.run_node` calls are outside that limit, which is why `dispatch` can `asyncio.gather` the selected specialists. Four specialists is the cap from `max_selected`.

## KiteBrief API contract

Base URL in development: `http://127.0.0.1:8090`. Production should be a private URL that only the KiteBrief backend can reach.

### Auth

| Header | Required |
| --- | --- |
| `Authorization: Bearer <FINANCE_V2_API_KEY>` | Yes when the key is set. `KITEBRIEF_API_KEY` is an alias. |
| `X-Finance-V2-Key` | Alternative to the bearer header. |
| `X-Firebase-AppCheck` | Only if `REQUIRE_APP_CHECK=true`. v2 checks that the header is non-empty. It does not validate the token. |
| `X-KiteBrief-Client` | Optional, ignored. Listed so the extension preflight succeeds. |

Empty key and `AUTH_MODE=dev` (the default) allows requests. `AUTH_MODE=required` rejects them with 401 even when the key is empty. `/health` is open. Comparison uses `hmac.compare_digest`.

CORS reflects the KiteBrief extension origins, `https://kitebrief.web.app`, `https://kitebrief.firebaseapp.com`, and localhost. It does not use `*`.

Rate limit defaults: 30 brief-class requests and 60 follow-ups per IP per minute. 429 uses KiteBrief's `RATE_LIMITED` code and `retryAfterSec`.

### `POST /api/brief`

This is the path the extension already tries first.

Request, same fields as `ResearchBriefRequest`:

```json
{
  "ticker": "TCS",
  "exchange": "NSE",
  "companyName": "Tata Consultancy Services",
  "forceRefresh": false
}
```

`exchange` is required and is `NSE` or `BSE`. The ticker is uppercased and must match `^[A-Z0-9.&-]{1,40}$` so names like `M&M` pass. There is no user query. The server routes the configured brief query: overview, news and filings, results, and analyst outlook.

Response `data` is a `CompanyResearchBundle`:

| Field | Starter value |
| --- | --- |
| `ticker`, `exchange`, `companyName` | From the request |
| `fetchedAt`, `expiresAt` | Now, and now plus six hours |
| `dataCompleteness` | `PARTIAL_NO_FUNDAMENTALS` |
| `fundamentals`, `analystConsensus`, `futureOutlook` | `null` |
| `catalystsAndFilings` | `[]` |
| `communityDebate` | empty bull and bear lists |
| `baseReport.executiveSnapshot` | The note, including the SEBI sentence for NSE and BSE |
| `baseReport.whatsDrivingItNow` | News section text, if news ran |
| `cacheStatus` | `MISS`, `HIT`, or `STALE_FALLBACK` |
| `warnings` | Routing summary, and a line that fundamentals are not filled |

`forceRefresh` bypasses a fresh entry. A failed refresh of a stale entry returns `STALE_FALLBACK`. The cache key is `{EXCHANGE}_{TICKER}`.

Errors use the extension's envelope: `INVALID_TICKER` (400), `UNAUTHORIZED` (401), `RATE_LIMITED` (429), `UPSTREAM_ERROR` (503).

### `POST /api/followup`

Request matches `FollowUpRequest` (`query` 1 to 500 characters). The response `data` is a `FollowUpContextSlice`:

- `routing.route` is one of `RED_FLAGS`, `FILINGS_CATALYSTS`, `BEAR_CASE`, `FUNDAMENTALS`, `CUSTOM`.
- `routing.selectedAgents` uses KiteBrief's names. `financials`, `outlook`, and `general` map to `fundamentals`. `news` and `sector` map to `news_filings`. ValuePickr is never selected here.
- `routing.rationale` names the v2 labels, the stage (`lexical`, `embedding`, or `llm`), and any dependency correction.
- `contextMarkdown` and `cloudAnswer` are both the note. The extension can show `cloudAnswer` when Gemini Nano is unavailable, which is the field it already has for a cloud fallback.
- `citations` is empty until live tools return URLs.

Cache key is `{EXCHANGE}_{TICKER}` plus the normalized query, for 30 minutes.

### `POST /v2/research` and `POST /v2/research/stream`

For a US symbol or a free-text question. Body: `ticker` (optional), `query` (required, up to 2,000 characters), `exchange` (`NSE`, `BSE`, `NASDAQ`, `NYSE`, `OTHER`), `forceRefresh` ignored on these two routes. They are not cached, because the query space is large.

JSON response: `report`, `decision` (the full routing record), `sections`. When `exchange` is `NSE` or `BSE` and a ticker is present, `data` is also the bundle above.

The stream is `application/x-ndjson`:

```json
{"type": "routing", "decision": {}}
{"type": "section", "section": {"agent": "news", "probability": 0.86, "raw": "..."}}
{"type": "token", "content": "# Research note"}
{"type": "report", "content": "the full note"}
{"type": "done"}
```

A failure line is `{"type": "error", "error": {"code", "message"}}`. The starter chunks the finished note into 48-character `token` events. A live model stream would replace that chunking. The event names are close to v1's `token` / `done` / `error` stream so a later UI can share a reader. v1's `trace` events are not reproduced.

### Client changes, in KiteBrief, not in this repo

No KiteBrief edit is required for a first integration if the KiteBrief backend proxies:

1. Add `FINANCE_V2_URL` and `FINANCE_V2_API_KEY` to the KiteBrief backend environment. Not to the extension.
2. In `backend/src/server.ts`, when that URL is set, forward `POST /api/brief` and `POST /api/followup` to v2 with `Authorization: Bearer`. Keep App Check and the existing rate limiter in front. Return v2's JSON unchanged, because it already uses `ok` / `data` / `error`.
3. Leave ValuePickr and the IndianAPI fundamentals path in KiteBrief when v2's `warnings` say fundamentals are absent. A practical merge is: keep today's bundle, and replace `baseReport.executiveSnapshot` with v2's note. That merge is KiteBrief work.

Direct extension changes, only if the proxy is skipped:

- Settings already store `apiBaseUrl`. Set it to the v2 origin. `fetchResearchBrief` already posts to `/api/brief`.
- Add the v2 origin to `host_permissions` in `extension/public/manifest.json`.
- Send `Authorization: Bearer` from `api-client.ts`. Do not put the key in the extension bundle. A user-supplied dev key in `chrome.storage.local` is acceptable for a local demo and is not acceptable for the Chrome Web Store build.
- Streaming needs a new reader. `fetchResearchBrief` expects one JSON body. Add a function that posts to `/v2/research/stream` and splits on newlines. The current side panel does not do this.
- The panel should keep rendering `—` for null fundamentals. `PARTIAL_NO_FUNDAMENTALS` is already a `DataCompleteness` value.

## ADK agent layout

Pinned to `google-adk==2.15.1`. Imports used:

```python
from google.adk import Workflow
from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.workflow import START, node
from google.adk.labs.classifiers import Binary, BinaryAnswer, LlmClassifier
```

`SequentialAgent`, `ParallelAgent`, and `LoopAgent` still import and are deprecated. New graphs should use `Workflow`.

| Node | Kind | Role |
| --- | --- | --- |
| `route` | `@node` function | Reads `ticker`, `query`, `exchange` from session state. Writes `routing`. |
| `dispatch` | `@node(rerun_on_resume=True)` | `ctx.run_node` for each selected specialist, `use_sub_branch=True`, then gathers. |
| `news_agent`, `financials_agent`, `outlook_agent`, `sector_agent`, `general_agent` | `@node` functions | Call the toolset. Return `{agent, probability, raw}`. |
| `report_writer` | `LlmAgent` | Optional. `output_key` is `llm_report`. Instruction forbids invented figures and buy/sell calls. |

`dispatch` must set `rerun_on_resume=True`. ADK 2.15.1 raises otherwise: a dynamic child can interrupt, and the parent has to run again to collect the result. `JoinNode` is not used. It waits for every predecessor that has an edge, including specialists the router did not select, so a conditional fan-out cannot close. Sub-branches keep specialist writes off the shared session keys. `dispatch` writes `sections` and `report` once, after the gather.

State keys for one request: `ticker`, `query`, `exchange`, `routing`, `sections`, `report`. Nothing uses the `app:` or `user:` prefixes, so a deleted session takes the evidence with it.

The runner is `InMemoryRunner(node=workflow, app_name="finance_v2")`. A `Workflow` is a `BaseNode`, not a `BaseAgent`, and the runner accepts it as `node=`.

## Eval plan

`v2/finance_v2/eval/cases.jsonl` has 15 questions, including the v1 examples (what the company does, a fiscal quarter, a mining-sector outlook) and the dependency cases (statements with no ticker, advice with no research ask). The harness scores exact set match and micro precision, recall, and F1. On this set the result is exact match 1.0, micro F1 1.0, fallback rate 0.2. That is a regression suite written with the scorer, not a held-out benchmark. The gate is exact match so a pattern edit that drops or adds a label fails `pytest` immediately.

Each case writes a run record. The summary uses the same params / metrics / config shape.

Next measurements, in order, once real traffic exists:

1. Sample the JSONL log. Label selected sets by hand. That file is the held-out set. Do not add those rows to `cases.jsonl` until the scorer is frozen.
2. Report fallback rate and the share of decisions with `stage=llm`. The LLM should stay the minority path. If it is not, the uncertain band is too wide or the patterns are too weak.
3. Score a threshold change by replaying logged queries through `route_query` with a different `Settings`. That is the ExperimentFlow loop: one change, the same metrics, keep the change only when F1 moves and the fallback rate does not jump.
4. Add a tool-plan check later: for "2025 Q2 results", `edgar_facts` is in the plan; for "balance sheet" without a quarter word, it is not. The API test already covers the quarter case.

A unit test also covers the LLM band with a fake classifier. The query "latest" scores news at 0.42. Without a classifier the decision falls back to general. With a classifier that returns news at 0.91, news is selected and `stage` is `llm`. A confident "2025 Q2 results" does not call the classifier.

## Migration

v1 and v2 run side by side.

1. Land this package. Keep `uvicorn main:app` for the existing UI.
2. Run `python -m finance_v2` on port 8090. Default tools are offline, so a brief is a routed note with explicit fixture text, not market data.
3. Add the KiteBrief proxy described above, still in the KiteBrief repo, behind a flag.
4. Turn on `tools: live` only after `TAVILY_API_KEY` is set and `PYTHONPATH` includes the repo root so the live financials tool can import v1's `sec_edgar.py`. Cache the extracted text, not the raw companyfacts JSON, when that path is turned on.
5. Set `GEMINI_API_KEY` when the draft note should be rewritten by `report_writer`. The draft remains the response if the model call fails.
6. Point a copy of the v1 questions at `/v2/research/stream` and compare notes with `/research` before retiring LangGraph. Do not switch the UI in the same change as the router.
7. Delete the v1 graph only after the held-out routing file beats the 15-case suite on real queries and the KiteBrief proxy has been the sidebar's brief path.

`suggestions` and the NASDAQ autocomplete stay on v1. They are a UI concern, and loading `ticker.csv` is one of the costs v2 is not taking on.

## Risks

- ADK's workflow API moved quickly through 2026. `SequentialAgent` was deprecated in favor of `Workflow`, and `ClassifierNode` is experimental and single-label. The starter is pinned to 2.15.1. A floating upgrade can break `rerun_on_resume` or `run_node`.
- The Gemini rewrite path is wired and covered with a fake writer. It has not been called against a live model in this change. A bad `node_input` shape is caught, and the draft is returned. The note can therefore ignore the key until someone watches a live run.
- Offline briefs look like research and say they are fixtures. Shipping `tools: offline` behind the production proxy would put fixture text in the sidebar. The proxy flag should require `tools: live`.
- v2 does not verify App Check. A publicly reachable process with `AUTH_MODE=dev` is an open research proxy. Bind loopback until the bearer key is set.
- The serialized runner will queue if the sidebar and the v1 UI both move here. That is acceptable for one user and not for a shared deployment.
- The 15-case F1 of 1.0 will not survive contact with paraphrases. Treating it as an accuracy claim would be wrong. It is a lock on the current rules.
- Advice-seeking detection is a regular expression. A polite "is this a reasonable holding" can miss it, and "price target" alone does not match (that phrase is an outlook question). The report instruction still forbids a recommendation when the model path is on. The draft path only adds the refusal sentence when the regex matches.
- Live EDGAR still depends on v1's `sec_edgar.py`. That module caches raw companyfacts in process globals. Calling it from v2 reintroduces the leak unless the live tool stops using `_companyfacts` or the cache is replaced first. The starter's live method does call `fetch_statement_facts`. Leave `tools: offline` until that cache is capped.

## How to run

From the repo root, with Python 3.11 or newer:

```bash
python -m venv v2/.venv
source v2/.venv/bin/activate
pip install -r v2/requirements.txt
cp v2/.env.example v2/.env
# optional: set FINANCE_V2_API_KEY and GEMINI_API_KEY

cd v2
python -m pytest
python -m finance_v2.eval
python -m finance_v2
```

The API listens on `http://127.0.0.1:8090`. `GET /health` is open. A brief:

```bash
curl -s -X POST http://127.0.0.1:8090/api/brief \
  -H 'Content-Type: application/json' \
  -d '{"ticker":"TCS","exchange":"NSE","companyName":"Tata Consultancy Services"}'
```

A US question:

```bash
curl -N -X POST http://127.0.0.1:8090/v2/research/stream \
  -H 'Content-Type: application/json' \
  -d '{"ticker":"AAPL","exchange":"NASDAQ","query":"2025 Q2 results"}'
```

If `FINANCE_V2_API_KEY` is set, send `Authorization: Bearer` with that value. Thresholds and cache bounds are in `v2/config.yaml`. Do not put keys in that file.
