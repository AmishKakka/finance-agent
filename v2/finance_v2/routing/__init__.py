"""Routing for v2. Cheap multi-label scores, then an optional ADK classifier."""

from .router import RoutingDecision, route_query

__all__ = ["RoutingDecision", "route_query"]
