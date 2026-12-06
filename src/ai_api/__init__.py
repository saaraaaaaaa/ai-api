import json
import logging
import time
import uuid

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ai_api.db.models import Conversation, Message
from ai_api.db.session import get_db
from ai_api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummary,
)
from ai_api.services.chat_service import generate_reply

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

    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            }
        )
    )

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


@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    db: Session = Depends(get_db),  # noqa: B008
):
    try:
        if request.conversation_id:
            conversation = db.get(
                Conversation,
                request.conversation_id,
            )

            if conversation is None:
                raise HTTPException(
                    status_code=404,
                    detail="Conversation not found",
                )
        else:
            conversation = Conversation()
            db.add(conversation)
            db.flush()

        user_message = Message(
            conversation_id=conversation.id,
            role="user",
            content=request.message,
        )
        db.add(user_message)

        reply = generate_reply(request.message)

        assistant_message = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=reply,
        )
        db.add(assistant_message)

        db.commit()

        return ChatResponse(
            reply=reply,
            model="stub",
            conversation_id=conversation.id,
        )

    except Exception:
        db.rollback()
        raise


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
        host="127.0.0.1",
        port=8000,
    )
