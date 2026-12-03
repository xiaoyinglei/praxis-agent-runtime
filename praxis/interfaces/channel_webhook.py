"""Loopback HTTP boundary for registered channel sources."""

from __future__ import annotations

import asyncio
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from praxis.interfaces.sdk import ChannelConflictError, ChannelForbiddenError, Channels, ProviderError


def application(channels: Channels) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/events/{source_id}")
    async def receive(source_id: str, request: Request) -> JSONResponse:
        started = time.monotonic()
        try:
            async with asyncio.timeout(60):
                source = await asyncio.to_thread(channels.receive_source, source_id)
                config = source.registration.source
                deadline = started + config.timeout_seconds
                async with asyncio.timeout(deadline - time.monotonic()):
                    chunks = bytearray()
                    async for chunk in request.stream():
                        if len(chunks) + len(chunk) > config.max_body_bytes:
                            raise ProviderError("body_too_large")
                        chunks.extend(chunk)
                    raw_headers = request.headers.items()
                    headers = dict(raw_headers)
                    if len(headers) != len(raw_headers):
                        raise ProviderError("invalid")
                    receipt = await asyncio.to_thread(
                        channels.receive, source, headers, bytes(chunks), deadline=deadline,
                    )
                    return JSONResponse(receipt)
        except ChannelForbiddenError:
            return JSONResponse({"status": "forbidden"}, status_code=403)
        except ChannelConflictError:
            return JSONResponse({"status": "conflict"}, status_code=409)
        except ProviderError as exc:
            status_code = {
                "unauthenticated": 401, "forbidden": 403, "body_too_large": 413, "credential_unconfigured": 503,
            }.get(exc.reason, 400)
            return JSONResponse({"status": exc.reason}, status_code=status_code)
        except TimeoutError:
            return JSONResponse({"status": "deadline_exceeded"}, status_code=408)

    return app
