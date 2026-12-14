"""Small HTTP client for the DocuMind API, used by the Streamlit UI."""

from __future__ import annotations

from collections.abc import Sequence
from urllib.parse import quote

import httpx

# answers take ~30 s on CPU, longer while the model loads
TIMEOUT = httpx.Timeout(10.0, read=300.0)


class ApiError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code  # 0 = the API could not be reached
        self.detail = detail


class DocuMindClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000", http: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = http or httpx.Client(base_url=self.base_url, timeout=TIMEOUT)

    def _request(self, method: str, path: str, **kwargs) -> dict | list:
        try:
            resp = self._http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise ApiError(0, f"cannot reach the DocuMind API at {self.base_url} ({exc.__class__.__name__})") from exc
        if resp.is_error:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            if isinstance(detail, list):  # FastAPI validation errors
                detail = "; ".join(str(d.get("msg", d)) for d in detail)
            raise ApiError(resp.status_code, str(detail))
        return resp.json()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def documents(self) -> list[dict]:
        return self._request("GET", "/documents")

    def upload(self, filename: str, data: bytes) -> dict:
        return self._request("POST", "/documents", files={"file": (filename, data, "application/pdf")})

    def delete(self, filename: str) -> dict:
        return self._request("DELETE", f"/documents/{quote(filename, safe='')}")

    def ask(self, question: str, filenames: Sequence[str] | None = None) -> dict:
        return self._request("POST", "/ask", json={"question": question, "filenames": list(filenames or []) or None})

    def search(self, question: str, top_k: int = 5, filenames: Sequence[str] | None = None) -> dict:
        return self._request("POST", "/search", json={"question": question, "top_k": top_k,
                                                       "filenames": list(filenames or []) or None})
