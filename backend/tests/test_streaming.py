"""
Tests for Streaming Endpoints
==============================
Tests SSE endpoint registration and basic response structure.
"""

import json
import pytest
from unittest.mock import patch, AsyncMock, MagicMock

pytest.importorskip("sse_starlette")

from fastapi.testclient import TestClient
from main import app
from tests.conftest import collect_route_paths


client = TestClient(app)


class TestStreamingEndpointRegistration:
    """Verify all streaming endpoints are registered on the app."""

    def test_analyze_endpoint_exists(self):
        routes = collect_route_paths(app)
        assert "/api/stream/analyze" in routes

    def test_cover_letter_endpoint_exists(self):
        routes = collect_route_paths(app)
        assert "/api/stream/cover-letter" in routes

    def test_chat_endpoint_exists(self):
        routes = collect_route_paths(app)
        assert "/api/stream/chat" in routes

    def test_tailor_resume_endpoint_exists(self):
        routes = collect_route_paths(app)
        assert "/api/stream/tailor-resume" in routes


class TestStreamingEndpointValidation:
    """Test that streaming endpoints enforce query parameter validation."""

    def test_analyze_requires_job_description(self):
        response = client.get("/api/stream/analyze")
        assert response.status_code == 422

    def test_analyze_rejects_short_job_description(self):
        response = client.get("/api/stream/analyze?job_description=short")
        assert response.status_code == 422

    def test_chat_requires_message(self):
        response = client.get("/api/stream/chat")
        assert response.status_code == 422

    def test_cover_letter_requires_job_description(self):
        response = client.get("/api/stream/cover-letter")
        assert response.status_code == 422

    def test_tailor_resume_requires_job_description(self):
        response = client.get("/api/stream/tailor-resume")
        assert response.status_code == 422


class TestStreamingSSEFormat:
    """Test SSE response format with mocked AI client."""

    def test_analyze_returns_event_stream(self):
        async def chunks():
            for text in ("first", " second"):
                yield MagicMock(choices=[MagicMock(delta=MagicMock(content=text))])

        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(return_value=chunks())
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), patch(
            "routers.streaming.AsyncOpenAI", return_value=fake_client
        ):
            response = client.get("/api/stream/analyze", params={"job_description": "A senior Python developer role"})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text.index("event: started") < response.text.index('"content": "first"')
        assert response.text.index('"content": " second"') < response.text.index("event: done")
        assert "event: error" not in response.text

    def test_provider_failure_stays_an_sse_error_after_streaming_starts(self):
        fake_client = MagicMock()
        fake_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("synthetic outage"))
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), patch(
            "routers.streaming.AsyncOpenAI", return_value=fake_client
        ):
            response = client.get("/api/stream/chat", params={"message": "hello"})
        assert response.status_code == 200
        assert "event: started" in response.text
        assert "event: error" in response.text
        assert "event: done" not in response.text
        assert "synthetic outage" not in response.text


@pytest.mark.parametrize("path, params", [
    ("/api/stream/analyze", {"job_description": "A senior Python developer role"}),
    ("/api/stream/cover-letter", {"job_description": "A senior Python developer role"}),
    ("/api/stream/chat", {"message": "hello"}),
    ("/api/stream/tailor-resume", {"job_description": "A senior Python developer role"}),
])
def test_missing_configuration_returns_json_503_before_sse_headers(monkeypatch, path, params):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    response = client.get(path, params=params)
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"error": "AI service not configured"}
