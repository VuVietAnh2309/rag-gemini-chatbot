import pytest

import gemini_api


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body


def fake_post(calls, status=200, body=None):
    body = body if body is not None else {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    def post(url, json, headers, timeout):
        calls.append({"url": url, "json": json, "headers": headers})
        return FakeResponse(status, body)

    return post


def test_key_goes_in_header_not_url(monkeypatch):
    calls = []
    monkeypatch.setattr(gemini_api.requests, "post", fake_post(calls))
    assert gemini_api.generate("xin chào", api_key="secret") == "ok"
    assert "secret" not in calls[0]["url"]
    assert calls[0]["headers"]["x-goog-api-key"] == "secret"


def test_default_model_is_not_retired_1_5(monkeypatch):
    calls = []
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(gemini_api.requests, "post", fake_post(calls))
    gemini_api.generate("x", api_key="k")
    assert "1.5" not in calls[0]["url"]
    assert gemini_api.DEFAULT_MODEL in calls[0]["url"]


def test_model_override_from_env(monkeypatch):
    calls = []
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(gemini_api.requests, "post", fake_post(calls))
    gemini_api.generate("x", api_key="k")
    assert "/gemini-test:generateContent" in calls[0]["url"]


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        gemini_api.generate("x")


def test_http_error_and_empty_candidates(monkeypatch):
    monkeypatch.setattr(gemini_api.requests, "post", fake_post([], status=404, body="not found"))
    assert gemini_api.generate("x", api_key="k").startswith("Lỗi 404")
    monkeypatch.setattr(gemini_api.requests, "post", fake_post([], body={"candidates": []}))
    assert gemini_api.generate("x", api_key="k") == "Không tìm thấy câu trả lời hợp lệ."
