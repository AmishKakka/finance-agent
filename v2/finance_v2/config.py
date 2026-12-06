"""Load the non-secret YAML config and overlay environment variables.

Mirrors ExperimentFlow: the YAML file is the run shape, and secrets stay in
the environment. This module never writes secrets and never logs their values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent
V2_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = V2_ROOT.parent
DEFAULT_CONFIG_PATH = V2_ROOT / "config.yaml"

_ENV_LOADED = False


def load_env() -> None:
    """Load a local .env without overriding variables that are already set."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    for path in (V2_ROOT / ".env", REPO_ROOT / ".env"):
        if path.is_file():
            load_dotenv(path, override=False)


def _env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return parsed if parsed > 0 else default


@dataclass(frozen=True)
class Settings:
    select_threshold: float = 0.55
    uncertain_low: float = 0.35
    lexical_weight: float = 0.5
    embedding_weight: float = 0.5
    embedding_confirm_min: float = 0.72
    max_selected: int = 4
    evidence_chars: int = 4000
    total_evidence_chars: int = 12000
    cache_ttl_seconds: int = 6 * 60 * 60
    cache_max_entries: int = 64
    cache_max_bytes: int = 8 * 1024 * 1024
    followup_ttl_seconds: int = 30 * 60
    router_model: str = "gemini-2.5-flash"
    report_model: str = "gemini-2.5-flash"
    host: str = "127.0.0.1"
    port: int = 8090
    rate_limit_brief: int = 30
    rate_limit_followup: int = 60
    rate_window_seconds: int = 60
    tools: str = "offline"
    brief_query: str = (
        "Company overview, recent news and filings, latest financial results, "
        "and analyst outlook."
    )
    gemini_api_key: str = ""
    api_key: str = ""
    auth_mode: str = "dev"
    require_app_check: bool = False
    decision_log_path: str = ""
    allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: (
            "chrome-extension://cbenockfaagjhciebicfpecholkoibnc",
            "chrome-extension://pfnknjlebebfjldmhcefdmlphebkpdhl",
            "https://kitebrief.web.app",
            "https://kitebrief.firebaseapp.com",
        )
    )

    @property
    def auth_required(self) -> bool:
        if self.api_key:
            return True
        return self.auth_mode.strip().lower() == "required"

    def public_snapshot(self) -> dict:
        """Config fields that are safe to store on a routing run record."""
        return {
            "select_threshold": self.select_threshold,
            "uncertain_low": self.uncertain_low,
            "lexical_weight": self.lexical_weight,
            "embedding_weight": self.embedding_weight,
            "embedding_confirm_min": self.embedding_confirm_min,
            "max_selected": self.max_selected,
            "evidence_chars": self.evidence_chars,
            "cache_ttl_seconds": self.cache_ttl_seconds,
            "cache_max_entries": self.cache_max_entries,
            "tools": self.tools,
            "router_model": self.router_model,
            "report_model": self.report_model,
            "llm_configured": bool(self.gemini_api_key),
            "auth_required": self.auth_required,
        }


def _yaml_dict(path: Path) -> dict:
    if not path.is_file():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file {path} must be a mapping.")
    return loaded


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name) or {}
    return value if isinstance(value, dict) else {}


def load_settings(path: Path | None = None) -> Settings:
    load_env()
    raw = _yaml_dict(path or DEFAULT_CONFIG_PATH)
    routing = _section(raw, "routing")
    memory = _section(raw, "memory")
    models = _section(raw, "models")
    server = _section(raw, "server")
    brief = _section(raw, "brief")

    api_key = _env_str("FINANCE_V2_API_KEY") or _env_str("KITEBRIEF_API_KEY")
    auth_mode = _env_str("AUTH_MODE", "dev")
    return Settings(
        select_threshold=float(routing.get("select_threshold", 0.55)),
        uncertain_low=float(routing.get("uncertain_low", 0.35)),
        lexical_weight=float(routing.get("lexical_weight", 0.5)),
        embedding_weight=float(routing.get("embedding_weight", 0.5)),
        embedding_confirm_min=float(routing.get("embedding_confirm_min", 0.72)),
        max_selected=int(routing.get("max_selected", 4)),
        evidence_chars=int(memory.get("evidence_chars", 4000)),
        total_evidence_chars=int(memory.get("total_evidence_chars", 12000)),
        cache_ttl_seconds=int(memory.get("cache_ttl_seconds", 21600)),
        cache_max_entries=int(memory.get("cache_max_entries", 64)),
        cache_max_bytes=int(memory.get("cache_max_bytes", 8 * 1024 * 1024)),
        followup_ttl_seconds=int(memory.get("followup_ttl_seconds", 1800)),
        router_model=str(models.get("router", "gemini-2.5-flash")),
        report_model=str(models.get("report", "gemini-2.5-flash")),
        host=_env_str("HOST", str(server.get("host", "127.0.0.1"))),
        port=_env_int("PORT", int(server.get("port", 8090))),
        rate_limit_brief=int(server.get("rate_limit_brief", 30)),
        rate_limit_followup=int(server.get("rate_limit_followup", 60)),
        rate_window_seconds=int(server.get("rate_window_seconds", 60)),
        tools=str(server.get("tools", "offline")),
        brief_query=str(
            brief.get(
                "query",
                "Company overview, recent news and filings, latest financial results, and analyst outlook.",
            )
        ),
        gemini_api_key=_env_str("GEMINI_API_KEY"),
        api_key=api_key,
        auth_mode=auth_mode,
        require_app_check=_env_bool("REQUIRE_APP_CHECK", False),
        decision_log_path=_env_str("ROUTING_LOG_PATH"),
    )
