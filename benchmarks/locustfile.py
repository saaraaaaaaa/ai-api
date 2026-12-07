from locust import HttpUser, between, task


class InferenceUser(HttpUser):
    wait_time = between(1, 3)

    @task(1)
    def health_check(self):
        with self.client.get(
            "/health", name="/health", catch_response=True
        ) as response:
            if response.status_code != 200:
                response.failure(f"Health check returned {response.status_code}")

    @task(1)
    def readiness_check(self):
        with self.client.get("/ready", name="/ready", catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"Readiness check returned {response.status_code}")

    @task(5)
    def chat_completion(self):
        with self.client.post(
            "/chat",
            json={
                "message": "Explain how an inference API handles concurrent requests."
            },
            name="/chat",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Chat returned {response.status_code}")
                return

            try:
                body = response.json()
                if not body.get("reply") or not body.get("conversation_id"):
                    response.failure("Chat response is missing expected fields")
            except (ValueError, AttributeError):
                response.failure("Chat response was not valid JSON")

    @task(2)
    def chat_stream(self):
        with self.client.post(
            "/chat/stream",
            json={"message": "Describe a streaming inference response."},
            name="/chat/stream",
            catch_response=True,
            stream=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"Streaming chat returned {response.status_code}")
                return

            body = response.text
            if "data: [DONE]" not in body:
                response.failure("Streaming response did not finish with [DONE]")
