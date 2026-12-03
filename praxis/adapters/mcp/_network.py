"""Host transport for remote MCP requests."""

import os

import httpx

from praxis.adapters.web.client import public_http_transport


def mcp_http_transport() -> httpx.AsyncBaseTransport:
    """Use an explicitly trusted host proxy when configured, otherwise pin public DNS."""
    return public_http_transport(proxy_url=os.environ.get("PRAXIS_MCP_PROXY"))
