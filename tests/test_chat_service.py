from ai_api.db.models import Conversation, Message
from ai_api.services.chat_service import build_messages


def test_build_messages(test_db):
    conversation = Conversation()
    test_db.add(conversation)
    test_db.flush()

    test_db.add_all(
        [
            Message(
                conversation_id=conversation.id,
                role="user",
                content="Hello",
            ),
            Message(
                conversation_id=conversation.id,
                role="assistant",
                content="Hi there",
            ),
        ]
    )
    test_db.flush()

    messages = build_messages(test_db, conversation.id)

    assert messages == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]
