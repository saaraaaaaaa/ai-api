import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ai_api import app
from ai_api.db import models  # noqa: F401
from ai_api.db.base import Base
from ai_api.db.session import get_db
from tests.fake_provider import FakeProvider


@pytest.fixture
def test_db():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    connection = engine.connect()
    transaction = connection.begin()

    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
    )

    def override_get_db():
        yield session

    app.dependency_overrides[get_db] = override_get_db
    app.state.session_factory = lambda: session

    try:
        yield session
    finally:
        app.dependency_overrides.clear()
        app.state.session_factory = None
        session.close()
        transaction.rollback()
        connection.close()
        engine.dispose()


@pytest.fixture
def client(test_db):
    app.state.llm_provider = FakeProvider()

    with TestClient(
        app,
        raise_server_exceptions=False,
    ) as test_client:
        yield test_client

    app.state.llm_provider = None
