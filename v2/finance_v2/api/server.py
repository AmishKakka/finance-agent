"""HTTP API for the KiteBrief sidebar and for a direct research client.

KiteBrief already posts to /api/brief and /api/followup and already accepts
{ok: true, data}. Those two routes speak that shape. /v2/research is the
richer contract, including the routing decision. /v2/research/stream is NDJSON.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .. import __version__
from ..config import Settings, load_settings
from ..memory import AAPL_COMPANYFACTS_BYTES, SEC_TICKER_MAP_BYTES, v1_disk_footprint
from ..routing.llm_fallback import build_gemini_classifier
from ..service import ResearchService
from ..tracking import DecisionLog
from .auth import authorize
from .present import to_bundle, to_followup
from .schemas import BriefRequest, FollowUpRequest, ResearchRequest

_SYMBOL = re.compile(r"^[A-Z0-9.&-]{1,40}$")


class WindowLimiter:
    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        recent = [stamp for stamp in self._hits[key] if now - stamp < self.window_seconds]
        if len(recent) >= self.limit:
            self._hits[key] = recent
            retry = int(self.window_seconds - (now - recent[0])) + 1
            return False, max(retry, 1)
        recent.append(now)
        self._hits[key] = recent
        return True, 0


def _error(status: int, code: str, message: str, retry_after: int | None = None) -> JSONResponse:
    body: dict = {"ok": False, "error": {"code": code, "message": message}}
    if retry_after is not None:
        body["error"]["retryAfterSec"] = retry_after
    headers = {"Retry-After": str(retry_after)} if retry_after else None
    return JSONResponse(status_code=status, content=body, headers=headers)


def _origin_allowed(origin: str, settings: Settings) -> bool:
    if not origin:
        return False
    if origin in settings.allowed_origins:
        return True
    return origin.startswith("http://localhost") or origin.startswith("http://127.0.0.1")


def _normalize_symbol(ticker: str) -> str | None:
    symbol = ticker.strip().upper()
    if not _SYMBOL.match(symbol):
        return None
    return symbol


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    log_path = None
    if settings.decision_log_path:
        from pathlib import Path

        log_path = Path(settings.decision_log_path)
    classifier = build_gemini_classifier(settings.router_model, settings.gemini_api_key)
    service = ResearchService(
        settings,
        classifier=classifier,
        log=DecisionLog(log_path),
    )
    brief_limiter = WindowLimiter(settings.rate_limit_brief, settings.rate_window_seconds)
    follow_limiter = WindowLimiter(settings.rate_limit_followup, settings.rate_window_seconds)
    app = FastAPI(title="Agent Warren v2", version=__version__)
    app.state.settings = settings
    app.state.service = service

    @app.middleware("http")
    async def cors(request: Request, call_next):
        if request.method == "OPTIONS":
            response = Response(status_code=204)
        else:
            response = await call_next(request)
        origin = request.headers.get("origin", "")
        if _origin_allowed(origin, settings):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = (
            "Content-Type, Authorization, X-Finance-V2-Key, "
            "X-Firebase-AppCheck, X-KiteBrief-Client"
        )
        return response

    def client_key(request: Request) -> str:
        if request.client is None:
            return "unknown"
        return request.client.host or "unknown"

    def gate(request: Request, limiter: WindowLimiter):
        message = authorize(request, settings)
        if message:
            code = "UNAUTHORIZED"
            return _error(401, code, message)
        allowed, retry = limiter.check(client_key(request))
        if not allowed:
            return _error(429, "RATE_LIMITED", "Too many requests. Please retry shortly.", retry)
        return None

    @app.get("/health")
    async def health():
        from ..config import REPO_ROOT

        return {
            "ok": True,
            "service": "finance-v2",
            "version": __version__,
            "tools": settings.tools,
            "authRequired": settings.auth_required,
            "llmConfigured": bool(settings.gemini_api_key),
            "cache": service.brief_cache.stats(),
            "v1Footprint": {
                "disk": v1_disk_footprint(REPO_ROOT),
                "aaplCompanyfactsBytes": AAPL_COMPANYFACTS_BYTES,
                "secTickerMapBytes": SEC_TICKER_MAP_BYTES,
            },
        }

    @app.post("/api/brief")
    async def brief(body: BriefRequest, request: Request):
        denied = gate(request, brief_limiter)
        if denied is not None:
            return denied
        symbol = _normalize_symbol(body.ticker)
        if symbol is None or body.exchange is None:
            return _error(
                400,
                "INVALID_TICKER",
                "ticker and exchange (NSE or BSE) are required.",
            )
        company = (body.companyName or symbol).strip()

        async def produce() -> dict:
            result = await service.research(symbol, settings.brief_query, body.exchange)
            return to_bundle(
                result,
                ticker=symbol,
                exchange=body.exchange,
                company_name=company,
                cache_status="MISS",
                ttl_seconds=settings.cache_ttl_seconds,
                tools_mode=settings.tools,
            )

        try:
            bundle, status = await service.brief_cache.coalesce(
                f"{body.exchange}_{symbol}",
                produce,
                force=body.forceRefresh,
            )
        except Exception:
            return _error(503, "UPSTREAM_ERROR", "The research run failed. Please retry.")
        bundle = {**bundle, "cacheStatus": "HIT" if status in {"HIT", "COALESCED"} else (
            "STALE_FALLBACK" if status == "STALE_FALLBACK" else "MISS"
        )}
        return {"ok": True, "data": bundle}

    @app.post("/api/followup")
    async def followup(body: FollowUpRequest, request: Request):
        denied = gate(request, follow_limiter)
        if denied is not None:
            return denied
        symbol = _normalize_symbol(body.ticker)
        if symbol is None or body.exchange is None:
            return _error(400, "INVALID_TICKER", "ticker and exchange (NSE or BSE) are required.")
        company = (body.companyName or symbol).strip()
        cache_key = f"{body.exchange}_{symbol}:{body.query.strip().lower()}"

        async def produce() -> dict:
            result = await service.research(symbol, body.query, body.exchange)
            return to_followup(
                result,
                ticker=symbol,
                exchange=body.exchange,
                company_name=company,
            )

        try:
            payload, _status = await service.followup_cache.coalesce(cache_key, produce)
        except Exception:
            return _error(503, "UPSTREAM_ERROR", "The follow-up run failed. Please retry.")
        return {"ok": True, "data": payload}

    @app.post("/v2/research")
    async def research(body: ResearchRequest, request: Request):
        denied = gate(request, brief_limiter)
        if denied is not None:
            return denied
        symbol = body.ticker.strip().upper()
        if symbol and _normalize_symbol(symbol) is None:
            return _error(400, "INVALID_TICKER", "Ticker contains unsupported characters.")
        exchange = body.exchange or ""
        try:
            result = await service.research(symbol, body.query, exchange)
        except Exception:
            return _error(503, "UPSTREAM_ERROR", "The research run failed. Please retry.")
        response = {
            "ok": True,
            "report": result.report,
            "decision": result.decision.as_dict(),
            "sections": result.sections,
        }
        if exchange in {"NSE", "BSE"} and symbol:
            response["data"] = to_bundle(
                result,
                ticker=symbol,
                exchange=exchange,
                company_name=symbol,
                cache_status="MISS",
                ttl_seconds=settings.cache_ttl_seconds,
                tools_mode=settings.tools,
            )
        return response

    @app.post("/v2/research/stream")
    async def research_stream(body: ResearchRequest, request: Request):
        denied = gate(request, brief_limiter)
        if denied is not None:
            return denied
        symbol = body.ticker.strip().upper()
        if symbol and _normalize_symbol(symbol) is None:
            return _error(400, "INVALID_TICKER", "Ticker contains unsupported characters.")

        async def generate():
            try:
                async for event in service.stream(symbol, body.query, body.exchange or ""):
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except Exception:
                yield json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "code": "UPSTREAM_ERROR",
                            "message": "The research run failed. Please retry.",
                        },
                    }
                ) + "\n"

        return StreamingResponse(generate(), media_type="application/x-ndjson")

    return app


app = create_app()
