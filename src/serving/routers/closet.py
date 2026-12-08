"""Expose the closet demo's JSON and image endpoints on the storefront origin."""

from http.client import HTTPConnection, HTTPSConnection
from http.client import HTTPException as HTTPClientError
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from src.common.config import env

router = APIRouter()
MAX_BODY_BYTES = 8_000_000  # Same limit as the closet service.


def _forward(request: Request, body: bytes | None = None) -> Response:
    origin = urlsplit(env("CLOSET_SERVICE_URL") or "http://127.0.0.1:8767")
    target = quote(request.url.path, safe="/")
    if request.url.query:
        target += "?" + request.url.query

    connection_type = {"http": HTTPConnection, "https": HTTPSConnection}.get(origin.scheme)
    if not connection_type or not origin.hostname or origin.path.rstrip("/") or origin.query or origin.fragment:
        raise HTTPException(503, "옷장 서비스 주소 설정을 확인해 주세요.")
    connection = connection_type(origin.hostname, origin.port, timeout=30)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(request.method, target, body=body, headers=headers)
        upstream = connection.getresponse()
        return Response(upstream.read(), status_code=upstream.status, headers={
            "content-type": upstream.getheader("Content-Type", "application/json"),
            "cache-control": upstream.getheader("Cache-Control", "no-store"),
            "x-content-type-options": "nosniff",
        })
    except (OSError, HTTPClientError) as exc:
        raise HTTPException(503, "옷장 서버에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.") from exc
    finally:
        connection.close()


def read_closet(request: Request) -> Response:
    return _forward(request)


async def update_closet(request: Request) -> Response:
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "JSON 형식으로 옷장 변경을 요청해 주세요.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise HTTPException(413, "옷장 요청이 너무 큽니다.")
        body.extend(chunk)
    return await run_in_threadpool(_forward, request, bytes(body))


# Register the actual closet methods. Other /api paths belong to this API server.
for resource in ("catalog", "profile", "outfits", "outfit", "discover", "survey", "saved-outfits", "preference-seed"):
    router.add_api_route(f"/api/closet/{resource}", read_closet, methods=["GET"], name=f"closet_get_{resource}")
for resource in ("profile", "registration", "survey", "saved-outfits", "events"):
    router.add_api_route(f"/api/closet/{resource}", update_closet, methods=["POST"], name=f"closet_post_{resource}")


@router.get("/api/closet/products/{item_id}")
@router.get("/media/product/{item_id}")
@router.get("/media/outfit/{item_id}")
def read_closet_item(item_id: str, request: Request) -> Response:
    if item_id in {".", ".."}:
        raise HTTPException(404, "상품 또는 코디를 찾을 수 없어요.")
    return _forward(request)
