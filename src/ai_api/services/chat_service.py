from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_api.db.models import Message


def build_messages(
    db: Session,
    conversation_id,
) -> list[dict[str, str]]:
    statement = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc(), Message.id.asc())
    )

    history = db.scalars(statement).all()

    return [{"role": message.role, "content": message.content} for message in history]
