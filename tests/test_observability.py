def test_readiness_checks_database(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "database": "connected",
    }


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    response = client.get("/metrics")

    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]

    body = response.text

    assert "ai_api_http_requests_total" in body
    assert "ai_api_inference_requests_total" in body
    assert "ai_api_active_inferences" in body
    assert "ai_api_inference_duration_seconds" in body
