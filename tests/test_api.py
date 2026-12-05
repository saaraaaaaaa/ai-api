from fastapi.testclient import TestClient

from ai_api import app


client = TestClient(app)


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
    assert response.json() == {
        "reply": "You said: Hello AI",
        "model": "stub",
    }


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
