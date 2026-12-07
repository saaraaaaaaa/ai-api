import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ai_api.config import settings
from ai_api.db.models import Conversation, Message
from ai_api.db.session import SessionLocal, get_db
from ai_api.observability import HTTP_REQUEST_DURATION, HTTP_REQUESTS
from ai_api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummary,
)
from ai_api.services.admission import (
    InferenceAdmissionController,
    InferenceRejectedError,
)
from ai_api.services.chat_service import build_messages
from ai_api.services.llm_provider import (
    LLMConfigurationError,
    LLMUnavailableError,
    OpenAICompatibleProvider,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ai_api")


@asynccontextmanager
async def lifespan(application: FastAPI):
    limits = httpx.Limits(
        max_connections=settings.http_max_connections,
        max_keepalive_connections=settings.http_max_keepalive_connections,
    )
    timeout = httpx.Timeout(settings.llm_timeout_seconds)

    async with httpx.AsyncClient(
        limits=limits,
        timeout=timeout,
    ) as client:
        application.state.http_client = client

        if application.state.session_factory is None:
            application.state.session_factory = SessionLocal

        application.state.admission = InferenceAdmissionController(
            max_concurrent=settings.llm_max_concurrent_requests,
            max_waiting=settings.llm_max_waiting_requests,
            queue_timeout_seconds=settings.llm_queue_timeout_seconds,
        )

        if application.state.llm_provider is None:
            application.state.llm_provider = OpenAICompatibleProvider(
                client=client,
                admission=application.state.admission,
            )

        try:
            yield
        finally:
            application.state.llm_provider = None


app = FastAPI(
    title="AI Inference API",
    version="0.2.0",
    lifespan=lifespan,
)

app.state.llm_provider = None
app.state.session_factory = None


def get_llm_provider(request: Request) -> OpenAICompatibleProvider:
    return request.app.state.llm_provider


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    started = time.perf_counter()

    response = await call_next(request)

    duration = time.perf_counter() - started
    route = request.scope.get("route")
    path = getattr(route, "path", request.url.path)

    if path != "/metrics":
        HTTP_REQUESTS.labels(
            method=request.method,
            path=path,
            status=str(response.status_code),
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            path=path,
        ).observe(duration)

    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": round(duration * 1000, 2),
            }
        )
    )

    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(InferenceRejectedError)
async def inference_rejected_handler(
    request: Request,
    exc: InferenceRejectedError,
):
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": "2"},
        content={
            "error": {
                "code": "inference_capacity_exceeded",
                "message": str(exc),
            }
        },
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


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    request_id = getattr(request.state, "request_id", None)

    logger.exception(
        json.dumps(
            {
                "event": "unhandled_exception",
                "request_id": request_id,
                "error_type": type(exc).__name__,
            }
        )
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


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def readiness_check(
    db: Session = Depends(get_db),  # noqa: B008
) -> dict[str, str]:
    db.execute(text("SELECT 1"))
    return {"status": "ready", "database": "connected"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    http_request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    provider=Depends(get_llm_provider),  # noqa: B008
):
    try:
        is_new_conversation = request.conversation_id is None

        if is_new_conversation:
            conversation = Conversation()
            db.add(conversation)
            db.flush()
        else:
            conversation = db.get(Conversation, request.conversation_id)
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found")

        conversation_id = conversation.id

        db.add(
            Message(
                conversation_id=conversation_id,
                role="user",
                content=request.message,
            )
        )
        db.flush()

        messages = build_messages(db, conversation_id)

        # Release the DB connection while inference is running.
        db.rollback()

        reply, model = await provider.complete(messages)

    except HTTPException:
        db.rollback()
        raise
    except LLMConfigurationError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMUnavailableError as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception:
        db.rollback()
        raise

    # Save the user and assistant messages atomically after inference succeeds.
    persistence_db = http_request.app.state.session_factory()
    try:
        if is_new_conversation:
            persistence_db.add(Conversation(id=conversation_id))
        elif persistence_db.get(Conversation, conversation_id) is None:
            raise HTTPException(status_code=404, detail="Conversation not found")

        persistence_db.add_all(
            [
                Message(
                    conversation_id=conversation_id,
                    role="user",
                    content=request.message,
                ),
                Message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=reply,
                ),
            ]
        )
        persistence_db.commit()
    except Exception:
        persistence_db.rollback()
        raise
    finally:
        persistence_db.close()

    return ChatResponse(
        reply=reply,
        model=model,
        conversation_id=conversation_id,
    )


@app.post("/chat/stream")
async def chat_stream(
    chat_request: ChatRequest,
    http_request: Request,
    db: Session = Depends(get_db),  # noqa: B008
    provider=Depends(get_llm_provider),  # noqa: B008
):
    if chat_request.conversation_id:
        conversation = db.get(Conversation, chat_request.conversation_id)

        if conversation is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found",
            )
    else:
        conversation = Conversation()
        db.add(conversation)
        db.flush()

    conversation_id = conversation.id

    db.add(
        Message(
            conversation_id=conversation_id,
            role="user",
            content=chat_request.message,
        )
    )
    db.commit()

    messages = build_messages(db, conversation_id)
    db.close()

    session_factory = http_request.app.state.session_factory

    async def generate():
        collected = []

        try:
            async for token in provider.stream(messages):
                collected.append(token)
                yield f"data: {json.dumps({'delta': token})}\n\n"

            reply = "".join(collected)

            if reply:
                persistence_db = session_factory()
                try:
                    persistence_db.add(
                        Message(
                            conversation_id=conversation_id,
                            role="assistant",
                            content=reply,
                        )
                    )
                    persistence_db.commit()
                except Exception:
                    persistence_db.rollback()
                    raise
                finally:
                    persistence_db.close()

            yield "data: [DONE]\n\n"

        except InferenceRejectedError as exc:
            error = {
                "error": str(exc),
                "code": "inference_capacity_exceeded",
            }
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"

        except (LLMConfigurationError, LLMUnavailableError) as exc:
            error = {"error": str(exc)}
            yield f"event: error\ndata: {json.dumps(error)}\n\n"
            yield "data: [DONE]\n\n"

        except asyncio.CancelledError:
            raise

        except Exception:
            logger.exception("Streaming inference failed")
            yield 'event: error\ndata: {"error":"Streaming failed"}\n\n'
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get(
    "/conversations",
    response_model=ConversationListResponse,
)
def list_conversations(
    db: Session = Depends(get_db),  # noqa: B008
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    total = db.scalar(select(func.count()).select_from(Conversation))

    statement = (
        select(
            Conversation.id,
            Conversation.created_at,
            func.count(Message.id).label("message_count"),
        )
        .outerjoin(
            Message,
            Message.conversation_id == Conversation.id,
        )
        .group_by(Conversation.id)
        .order_by(
            Conversation.created_at.desc(),
            Conversation.id.desc(),
        )
        .offset(offset)
        .limit(limit)
    )

    rows = db.execute(statement).all()

    items = [
        ConversationSummary(
            id=row.id,
            created_at=row.created_at,
            message_count=row.message_count,
        )
        for row in rows
    ]

    return ConversationListResponse(
        items=items,
        total=total or 0,
        limit=limit,
        offset=offset,
    )


@app.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
)
def get_conversation(
    conversation_id: uuid.UUID,
    db: Session = Depends(get_db),  # noqa: B008
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    conversation = db.get(Conversation, conversation_id)

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    total_messages = db.scalar(
        select(func.count())
        .select_from(Message)
        .where(Message.conversation_id == conversation_id)
    )

    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(
            Message.created_at.asc(),
            Message.id.asc(),
        )
        .offset(offset)
        .limit(limit)
    )

    messages = db.scalars(statement).all()

    return ConversationDetailResponse(
        id=conversation.id,
        created_at=conversation.created_at,
        messages=messages,
        total_messages=total_messages or 0,
        limit=limit,
        offset=offset,
    )


def main() -> None:
    uvicorn.run(
        "ai_api:app",
        host="0.0.0.0",
        port=8000,
    )
