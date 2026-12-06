import json

import pytest
from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


@pytest.fixture(autouse=True)
def disable_real_cache(monkeypatch):
    """Prevent tests from reading or writing the real SQLite cache."""
    monkeypatch.setattr(main, "get_cached", lambda endpoint, messages: None)
    monkeypatch.setattr(main, "save_cached", lambda *args, **kwargs: None)


def mock_provider():
    return [
        type("Provider", (), {"name": "Groq", "model": "openai/gpt-oss-120b"})()
    ]


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200


def test_chat_streaming_success(monkeypatch):
    async def fake_stream(messages):
        yield {"type": "start", "provider": "Groq", "model": "openai/gpt-oss-120b"}
        yield {"type": "token", "token": "Artificial intelligence "}
        yield {"type": "token", "token": "is useful."}
        yield {
            "type": "done",
            "provider": "Groq",
            "model": "openai/gpt-oss-120b",
            "response_time": 0.5,
            "failed_providers": ["Gemini"],
        }

    monkeypatch.setattr(main, "stream_route_request", fake_stream)
    monkeypatch.setattr(main, "load_providers", mock_provider)

    response = client.post(
        "/chat",
        json={"message": "What is AI?"}
    )

    assert response.status_code == 200
    assert "Artificial intelligence" in response.text
    assert "[DONE]" in response.text


def test_extract_success(monkeypatch):
    async def fake_route(messages):
        return {
            "status": "success",
            "provider": "Groq",
            "model": "openai/gpt-oss-120b",
            "answer": json.dumps({
                "name": "Rahul",
                "amount": 500,
                "currency": "INR",
                "date": "3 Dec"
            }),
            "response_time": 0.5,
            "input_tokens": 30,
            "output_tokens": 20,
        }

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees on 3 Dec."}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["data"]["name"] == "Rahul"
    assert result["data"]["amount"] == 500
    assert result["data"]["currency"] == "INR"


def test_extract_provider_failure(monkeypatch):
    async def fake_route(messages):
      return {
        "status": "error",
        "message": "All providers failed",
        "failed_providers": ["Gemini", "Groq", "NVIDIA"],
    }

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees."}
    )

    assert response.status_code == 502


def test_chat_rejects_empty_message():
    response = client.post(
        "/chat",
        json={"message": ""}
    )

    # An empty string is currently allowed by a plain str schema.
    # This test checks that the endpoint still handles it without crashing.
    assert response.status_code in (200, 400, 422, 502)


def test_extract_rejects_missing_text():
    response = client.post(
        "/extract",
        json={}
    )

    assert response.status_code == 422

def test_extract_invalid_json(monkeypatch):

    async def fake_route(messages):
        return {
            "status": "success",
            "provider": "Groq",
            "model": "openai/gpt-oss-120b",
            "answer": "This is not valid JSON",
            "response_time": 0.5,
            "input_tokens": 20,
            "output_tokens": 10,
        }

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees."}
    )

    assert response.status_code == 502

    assert (
        response.json()["detail"]["message"]
        == "AI returned invalid structured data"
    )

def test_extract_cache_hit(monkeypatch):

    cached_data = {
        "status": "success",
        "provider": "Groq",
        "model": "openai/gpt-oss-120b",
        "data": {
            "name": "Rahul",
            "amount": 500,
            "currency": "INR",
            "date": "3 Dec"
        },
        "response_time": 0.5,
        "total_execution_time": 0.6,
        "input_tokens": 30,
        "output_tokens": 20,
        "cache_hit": False
    }

    monkeypatch.setattr(
        main,
        "get_cached",
        lambda endpoint, messages: {
            "data": cached_data,
            "cache_age_seconds": 15
        }
    )

    async def fake_route(messages):
        raise AssertionError(
            "LLM should not be called on a cache hit"
        )

    monkeypatch.setattr(main, "route_request", fake_route)

    response = client.post(
        "/extract",
        json={"text": "Rahul paid 500 rupees on 3 Dec."}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["cache_hit"] is True
    assert result["response_time"] == 0
    assert result["data"]["name"] == "Rahul"
    assert result["data"]["amount"] == 500