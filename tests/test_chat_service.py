from ai_api.services.chat_service import generate_reply


def test_generate_reply():
    result = generate_reply("Hello AI")

    assert result == "You said: Hello AI"


def test_generate_reply_empty_string():
    result = generate_reply("")

    assert result == "You said: "
