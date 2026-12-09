import os

import requests

# Gemini 1.5 đã bị Google gỡ khỏi API; đổi model bằng biến môi trường GEMINI_MODEL nếu cần.
DEFAULT_MODEL = "gemini-3.6-flash"
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _endpoint(model=None):
    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    return f"{API_BASE}/{model}:generateContent"


def generate(prompt, api_key=None, model=None, timeout=120):
    """Gửi một prompt tới Gemini và trả về văn bản của câu trả lời đầu tiên."""
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Chưa đặt GEMINI_API_KEY (export GEMINI_API_KEY=...)")
    # Key đi trong header để không lộ ra URL, log hay thông báo lỗi.
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(_endpoint(model), json=payload, headers=headers, timeout=timeout)
    if response.status_code != 200:
        return f"Lỗi {response.status_code}: {response.text}"
    try:
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        return "Không tìm thấy câu trả lời hợp lệ."
