import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=4000,
        description="The user's message",
    )
    conversation_id: uuid.UUID | None = None


class ChatResponse(BaseModel):
    reply: str
    model: str
    conversation_id: uuid.UUID


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: str
    content: str
    created_at: datetime


class ConversationSummary(BaseModel):
    id: uuid.UUID
    created_at: datetime
    message_count: int


class ConversationListResponse(BaseModel):
    items: list[ConversationSummary]
    total: int
    limit: int
    offset: int


class ConversationDetailResponse(BaseModel):
    id: uuid.UUID
    created_at: datetime
    messages: list[MessageResponse]
    total_messages: int
    limit: int
    offset: int
