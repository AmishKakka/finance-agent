"""Request bodies. Response dictionaries follow the KiteBrief TypeScript types."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Exchange = Literal["NSE", "BSE"]
ResearchExchange = Literal["NSE", "BSE", "NASDAQ", "NYSE", "OTHER"]


class BriefRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=40)
    exchange: Exchange | None = None
    companyName: str | None = Field(default=None, max_length=120)
    forceRefresh: bool = False


class FollowUpRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=40)
    exchange: Exchange | None = None
    companyName: str | None = Field(default=None, max_length=120)
    query: str = Field(min_length=1, max_length=500)
    category: Literal[
        "RED_FLAGS",
        "FILINGS_CATALYSTS",
        "BEAR_CASE",
        "FUNDAMENTALS",
        "CUSTOM",
    ] | None = None


class ResearchRequest(BaseModel):
    ticker: str = Field(default="", max_length=40)
    query: str = Field(min_length=1, max_length=2000)
    exchange: ResearchExchange | None = None
    forceRefresh: bool = False
