from ai_api.db.base import Base
from ai_api.db.models import Conversation, Message


def test_database_models_registered():
    assert "conversations" in Base.metadata.tables
    assert "messages" in Base.metadata.tables
    assert Conversation.__tablename__ == "conversations"


def test_message_has_conversation_foreign_key():
    table = Message.__table__

    foreign_keys = list(table.foreign_keys)

    assert len(foreign_keys) == 1
    assert foreign_keys[0].target_fullname == "conversations.id"
