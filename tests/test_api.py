from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_api import app, unexpected_exception_handler

client = TestClient(app)


def test_unexpected_error_response():
    from fastapi.testclient import TestClient

    test_app = FastAPI()

    @test_app.exception_handler(Exception)
    async def handler(request, exc):
        return await unexpected_exception_handler(request, exc)

    @test_app.get("/crash")
    def crash():
        raise RuntimeError("Database credentials leaked")

    test_client = TestClient(
        test_app,
        raise_server_exceptions=False,
    )

    response = test_client.get("/crash")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_server_error"
    assert "Database credentials leaked" not in response.text


def test_health_check():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_success():
    response = client.post(
        "/chat",
        json={"message": "Hello AI"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["reply"] == "You said: Hello AI"
    assert data["model"] == "stub"
    assert "conversation_id" in data

    assert len(data["conversation_id"]) == 36


def test_chat_empty_message():
    response = client.post(
        "/chat",
        json={"message": ""},
    )

    assert response.status_code == 422


def test_chat_missing_message():
    response = client.post(
        "/chat",
        json={},
    )

    assert response.status_code == 422


def test_chat_message_too_long():
    response = client.post(
        "/chat",
        json={"message": "a" * 4001},
    )

    assert response.status_code == 422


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
