
import json
import logging
import time
import uuid
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi import FastAPI, Request
from ai_api.services.chat_service import generate_reply
import uvicorn
from fastapi import FastAPI

from ai_api.schemas import ChatRequest, ChatResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai_api")

app = FastAPI(
    title="AI API",
    version="0.1.0",
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    errors = [
        {
            "field": ".".join(str(part) for part in error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Request validation failed",
                "details": errors,
            }
        },
    )
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = time.perf_counter()

    response = await call_next(request)

    duration_ms = round(
        (time.perf_counter() - start_time) * 1000, 2
    )

    logger.info(json.dumps({
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status_code": response.status_code,
        "duration_ms": duration_ms,
    }))

    response.headers["X-Request-ID"] = request_id

    return response

@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    request_id = getattr(request.state, "request_id", None)

    logger.exception(
        json.dumps({
            "event": "unhandled_exception",
            "request_id": request_id,
            "error_type": type(exc).__name__,
        })
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_server_error",
                "message": "An unexpected error occurred",
                "request_id": request_id,
            }
        },
    )

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    reply = generate_reply(request.message)

    return ChatResponse(
        reply=reply,
        model="stub",
    )


def main() -> None:
    uvicorn.run(
        "ai_api:app",
        host="127.0.0.1",
        port=8000,
    )

def test_chat_validation_error_format():
    response = client.post(
        "/chat",
        json={"message": ""},
    )

    assert response.status_code == 422

    data = response.json()

    assert data["error"]["code"] == "validation_error"
    assert data["error"]["message"] == "Request validation failed"
    assert len(data["error"]["details"]) > 0
    assert data["error"]["details"][0]["field"] == "body.message"
