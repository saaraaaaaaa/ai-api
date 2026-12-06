import uuid


def create_conversation(client, message: str) -> str:
    response = client.post(
        "/chat",
        json={"message": message},
    )
    assert response.status_code == 200
    return response.json()["conversation_id"]


def test_list_conversations_returns_conversation_counts(client):
    first_id = create_conversation(client, "First conversation")
    second_id = create_conversation(client, "Second conversation")

    response = client.get("/conversations")

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 2
    assert data["limit"] == 20
    assert data["offset"] == 0
    assert len(data["items"]) == 2

    returned_ids = {item["id"] for item in data["items"]}

    assert returned_ids == {first_id, second_id}
    assert all(item["message_count"] == 2 for item in data["items"])


def test_list_conversations_pagination(client):
    create_conversation(client, "First")
    create_conversation(client, "Second")
    create_conversation(client, "Third")

    first_page = client.get(
        "/conversations",
        params={"limit": 2, "offset": 0},
    )
    second_page = client.get(
        "/conversations",
        params={"limit": 2, "offset": 2},
    )

    assert first_page.status_code == 200
    assert second_page.status_code == 200

    first_items = first_page.json()["items"]
    second_items = second_page.json()["items"]

    assert len(first_items) == 2
    assert len(second_items) == 1

    first_ids = {item["id"] for item in first_items}
    second_ids = {item["id"] for item in second_items}

    assert first_ids.isdisjoint(second_ids)


def test_list_conversations_empty_database(client):
    response = client.get("/conversations")

    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["total"] == 0


def test_get_conversation_returns_messages(client):
    conversation_id = create_conversation(client, "Hello history")

    response = client.get(f"/conversations/{conversation_id}")

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == conversation_id
    assert data["total_messages"] == 2
    assert len(data["messages"]) == 2

    contents = {message["content"] for message in data["messages"]}

    assert contents == {
        "Hello history",
        "You said: Hello history",
    }


def test_get_conversation_message_pagination(client):
    conversation_id = create_conversation(client, "First message")

    client.post(
        "/chat",
        json={
            "message": "Second message",
            "conversation_id": conversation_id,
        },
    )

    first_page = client.get(
        f"/conversations/{conversation_id}",
        params={"limit": 2, "offset": 0},
    )
    second_page = client.get(
        f"/conversations/{conversation_id}",
        params={"limit": 2, "offset": 2},
    )

    assert first_page.status_code == 200
    assert second_page.status_code == 200

    assert first_page.json()["total_messages"] == 4
    assert len(first_page.json()["messages"]) == 2
    assert len(second_page.json()["messages"]) == 2

    first_ids = {message["id"] for message in first_page.json()["messages"]}
    second_ids = {message["id"] for message in second_page.json()["messages"]}

    assert first_ids.isdisjoint(second_ids)


def test_get_unknown_conversation_returns_404(client):
    unknown_id = str(uuid.uuid4())

    response = client.get(f"/conversations/{unknown_id}")

    assert response.status_code == 404


def test_conversation_pagination_rejects_invalid_limits(client):
    invalid_limit = client.get(
        "/conversations",
        params={"limit": 101},
    )
    invalid_offset = client.get(
        "/conversations",
        params={"offset": -1},
    )

    assert invalid_limit.status_code == 422
    assert invalid_offset.status_code == 422


def test_message_pagination_rejects_invalid_limits(client):
    conversation_id = create_conversation(client, "Hello")

    response = client.get(
        f"/conversations/{conversation_id}",
        params={"limit": 0},
    )

    assert response.status_code == 422
