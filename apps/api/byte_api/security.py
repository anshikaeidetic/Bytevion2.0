from __future__ import annotations

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from .config import Settings

LOCAL_ORIGINS = (
    "http://localhost:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3001",
)

CSP_VALUE = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self' ws: wss:; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "object-src 'none'"
)


_CORS_ALLOW_METHODS = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
_CORS_ALLOW_HEADERS = "Authorization, Content-Type, Accept, Origin, X-Requested-With"
_CORS_MAX_AGE = "600"


def allowed_cors_origins(settings: Settings) -> set[str]:
    """The exact set of browser origins allowed to make credentialed requests: the configured
    web origin(s) + the dashboard app URL, plus localhost in non-prod. The dashboard origin
    (BYTE_WEB_APP_URL / BYTE_WEB_ORIGIN, e.g. https://admin.bytevion.com) MUST be present so the
    real dashboard preflight succeeds -- its omission was the root of the failing CORS preflight."""
    origins: set[str] = {o.rstrip("/") for o in settings.cors_origins if o}
    if settings.web_app_url:
        origins.add(settings.web_app_url.rstrip("/"))
    if settings.environment not in {"prod", "production"}:
        origins.update(LOCAL_ORIGINS)
    return {o for o in origins if o}


def configure_security(app: FastAPI, settings: Settings) -> None:
    allowed_origins = allowed_cors_origins(settings)

    @app.middleware("http")
    async def cors(request: Request, call_next):
        # Explicit CORS so the contract is exact and testable (BV-056):
        #   * a VALID preflight (OPTIONS + Origin + Access-Control-Request-Method) from an
        #     allow-listed origin returns 204 with the echoed ACAO + allowed methods/headers;
        #   * Access-Control-Allow-Credentials: true is emitted ONLY alongside a concrete
        #     allow-listed ACAO (never credentials without an origin);
        #   * a non-allow-listed origin gets NO ACAO and NO credentials header (the browser
        #     then blocks it) rather than a credentialed wildcard.
        origin = request.headers.get("origin")
        is_allowed = bool(origin) and origin in allowed_origins
        if request.method == "OPTIONS" and request.headers.get("access-control-request-method"):
            response = Response(status_code=204)
            if is_allowed:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Credentials"] = "true"
                response.headers["Access-Control-Allow-Methods"] = _CORS_ALLOW_METHODS
                req_headers = request.headers.get("access-control-request-headers")
                response.headers["Access-Control-Allow-Headers"] = req_headers or _CORS_ALLOW_HEADERS
                response.headers["Access-Control-Max-Age"] = _CORS_MAX_AGE
                response.headers["Vary"] = "Origin"
            return response
        response = await call_next(request)
        if is_allowed:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Credentials"] = "true"
            existing_vary = response.headers.get("Vary")
            response.headers["Vary"] = f"{existing_vary}, Origin" if existing_vary and "Origin" not in existing_vary else (existing_vary or "Origin")
        return response

    @app.middleware("http")
    async def trust_forwarded_proto(request: Request, call_next):
        # Behind the ALB/proxy the connection to uvicorn is plain http while the public
        # scheme is https. Honour X-Forwarded-Proto so any URL FastAPI generates (e.g. a
        # redirect Location) is https -- never an http Location that would be sent under
        # HSTS. Only trust the forwarded value when the proxy actually set it.
        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if forwarded_proto in {"http", "https"}:
            request.scope["scheme"] = forwarded_proto
        return await call_next(request)

    @app.middleware("http")
    async def limit_request_body(request: Request, call_next):
        # Reject an over-size body up front (413) so a giant/runaway payload never gets buffered
        # or parsed and hangs the worker. Trusts the declared Content-Length; a streamed body
        # without one is still bounded by the receive-loop guard in Starlette/uvicorn.
        limit = settings.max_request_body_bytes
        if limit > 0:
            declared = request.headers.get("content-length")
            if declared is not None:
                try:
                    if int(declared) > limit:
                        return JSONResponse(
                            status_code=413,
                            content={"error": {"message": f"request body exceeds the {limit}-byte limit", "type": "invalid_request_error", "code": "BYTE_REQUEST_TOO_LARGE"}, "detail": "BYTE_REQUEST_TOO_LARGE"},
                        )
                except ValueError:
                    pass
        return await call_next(request)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
        response.headers.setdefault("Content-Security-Policy", CSP_VALUE)
        path = request.url.path
        if path.startswith("/api/") or path.startswith("/v1/"):
            response.headers.setdefault("Cache-Control", "no-store")
        if settings.hsts_enabled:
            response.headers.setdefault("Strict-Transport-Security", "max-age=63072000; includeSubDomains; preload")
        return response
