import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_api.db.models import Conversation, Message


def test_new_chat_persists_conversation_and_messages(
    client,
    test_db: Session,
):
    response = client.post(
        "/chat",
        json={"message": "Hello AI"},
    )

    assert response.status_code == 200

    data = response.json()
    conversation_id = uuid.UUID(data["conversation_id"])

    conversation = test_db.get(Conversation, conversation_id)
    assert conversation is not None

    messages = test_db.scalars(
        select(Message).where(Message.conversation_id == conversation_id)
    ).all()

    assert len(messages) == 2

    assert {message.role for message in messages} == {
        "user",
        "assistant",
    }

    assert {message.content for message in messages} == {
        "Hello AI",
        "Test response: Hello AI",
    }


def test_existing_conversation_is_reused(
    client,
    test_db: Session,
):
    first_response = client.post(
        "/chat",
        json={"message": "First message"},
    )

    assert first_response.status_code == 200

    conversation_id = first_response.json()["conversation_id"]

    second_response = client.post(
        "/chat",
        json={
            "message": "Second message",
            "conversation_id": conversation_id,
        },
    )

    assert second_response.status_code == 200
    assert second_response.json()["conversation_id"] == conversation_id

    messages = test_db.scalars(
        select(Message).where(Message.conversation_id == uuid.UUID(conversation_id))
    ).all()

    assert len(messages) == 4

    assert sum(message.role == "user" for message in messages) == 2
    assert sum(message.role == "assistant" for message in messages) == 2

    contents = {message.content for message in messages}

    assert "First message" in contents
    assert "Test response: First message" in contents
    assert "Second message" in contents
    assert "Test response: Second message" in contents


def test_unknown_conversation_returns_404(
    client,
    test_db: Session,
):
    unknown_id = str(uuid.uuid4())

    response = client.post(
        "/chat",
        json={
            "message": "Hello",
            "conversation_id": unknown_id,
        },
    )

    assert response.status_code == 404

    assert test_db.scalars(select(Conversation)).all() == []
    assert test_db.scalars(select(Message)).all() == []


class FailingProvider:
    async def complete(self, messages):
        from ai_api.services.llm_provider import LLMUnavailableError

        raise LLMUnavailableError("Simulated inference failure")


def test_failed_chat_does_not_leave_partial_records(
    client,
    test_db,
):
    from ai_api import app, get_llm_provider

    app.dependency_overrides[get_llm_provider] = lambda: FailingProvider()

    try:
        response = client.post(
            "/chat",
            json={"message": "This should fail"},
        )

        assert response.status_code == 502
        assert test_db.scalars(select(Conversation)).all() == []
        assert test_db.scalars(select(Message)).all() == []
    finally:
        app.dependency_overrides.pop(get_llm_provider, None)

    assert test_db.scalars(select(Conversation)).all() == []
    assert test_db.scalars(select(Message)).all() == []
