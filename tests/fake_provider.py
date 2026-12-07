from collections.abc import AsyncIterator


class FakeProvider:
    async def complete(self, messages):
        latest_message = messages[-1]["content"]
        return f"Test response: {latest_message}", "test-model"

    async def stream(self, messages) -> AsyncIterator[str]:
        response = f"Test response: {messages[-1]['content']}"

        for index, word in enumerate(response.split()):
            yield (" " if index else "") + word
