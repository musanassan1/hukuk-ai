"""FastAPI Request Logging Middleware.

Her HTTP isteğini otomatik olarak loglar:
- İstek yolu ve metodu
- Yanıt süresi (ms)
- HTTP durum kodu
- İstemci IP adresi
"""
import time
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from app.logging_config import get_logger

logger = get_logger("app.middleware.request")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Her isteğin süresini ve sonucunu otomatik olarak loglar."""

    async def dispatch(self, request: Request, call_next) -> Response:
        start_time = time.time()
        client_ip = request.client.host if request.client else "unknown"
        method = request.method
        path = request.url.path

        # Statik dosya ve health check'leri loglamayı atla
        skip_paths = {"/health", "/", "/favicon.ico", "/docs", "/openapi.json"}
        if path in skip_paths:
            return await call_next(request)

        try:
            response = await call_next(request)
            duration_ms = (time.time() - start_time) * 1000

            log_data = {
                "method": method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 1),
                "client_ip": client_ip,
            }

            if response.status_code >= 400:
                logger.warning(
                    f"{method} {path} → {response.status_code} ({duration_ms:.0f}ms)",
                    extra=log_data,
                )
            else:
                logger.info(
                    f"{method} {path} → {response.status_code} ({duration_ms:.0f}ms)",
                    extra=log_data,
                )

            return response

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error(
                f"{method} {path} → EXCEPTION ({duration_ms:.0f}ms): {str(e)}",
                extra={
                    "method": method,
                    "path": path,
                    "duration_ms": round(duration_ms, 1),
                    "client_ip": client_ip,
                    "error": str(e),
                },
                exc_info=True,
            )
            raise
