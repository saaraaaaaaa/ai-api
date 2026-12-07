import json

from sqlalchemy import select

from ai_api.db.models import Message
from ai_api.services.llm_provider import LLMUnavailableError


def test_stream_endpoint_returns_sse_and_persists_response(client, test_db):
    response = client.post(
        "/chat/stream",
        json={"message": "Hello AI"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in response.text

    events = [
        line.removeprefix("data: ").strip()
        for line in response.text.splitlines()
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]

    streamed_text = "".join(json.loads(event)["delta"] for event in events)

    assert streamed_text == "Test response: Hello AI"

    messages = test_db.scalars(
        select(Message).order_by(Message.created_at, Message.id)
    ).all()

    assert [message.role for message in messages] == [
        "user",
        "assistant",
    ]
    assert messages[0].content == "Hello AI"
    assert messages[1].content == "Test response: Hello AI"


def test_stream_failure_does_not_persist_partial_assistant_message(
    client,
    test_db,
):
    class FailingStreamProvider:
        async def complete(self, messages):
            return "unused", "test-model"

        async def stream(self, messages):
            yield "partial response"
            raise LLMUnavailableError("Provider disconnected")

    from ai_api import app

    app.state.llm_provider = FailingStreamProvider()

    try:
        response = client.post(
            "/chat/stream",
            json={"message": "Hello AI"},
        )
    finally:
        app.state.llm_provider = None

    assert response.status_code == 200
    assert "partial response" in response.text
    assert "event: error" in response.text
    assert "Provider disconnected" in response.text

    messages = test_db.scalars(select(Message)).all()

    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].content == "Hello AI"


def test_stream_queue_rejection_returns_sse_error_and_done(client, test_db):
    from ai_api import app
    from ai_api.services.admission import InferenceQueueTimeoutError

    class RejectedStreamProvider:
        async def complete(self, messages):
            return "unused", "test-model"

        async def stream(self, messages):
            raise InferenceQueueTimeoutError("Inference queue timed out")
            yield "unreachable"

    app.state.llm_provider = RejectedStreamProvider()

    try:
        response = client.post(
            "/chat/stream",
            json={"message": "Hello AI"},
        )
    finally:
        app.state.llm_provider = None

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "inference_capacity_exceeded" in response.text
    assert "data: [DONE]" in response.text

    messages = test_db.scalars(select(Message)).all()
    assert len(messages) == 1
    assert messages[0].role == "user"
