"""Thin HTTP client for the TubeQA API. Every call returns (data, error_message)."""

import os

import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def _call(method: str, path: str, timeout: float = 120, **kwargs):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.ConnectionError:
        return None, "The API is not reachable. Check that the api service is running."
    except requests.Timeout:
        return None, "The request timed out. Please try again."
    try:
        data = r.json()
    except ValueError:
        data = None
    if not r.ok:
        detail = data.get("detail") if isinstance(data, dict) else None
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(d.get("msg", "") for d in detail)
        return None, detail or f"Request failed ({r.status_code})."
    return data, None


def health():
    return _call("GET", "/health", timeout=5)


def videos(project_id: int | None = None):
    return _call("GET", "/videos", params={"project_id": project_id} if project_id is not None else None, timeout=15)


def projects():
    return _call("GET", "/projects", timeout=10)


def create_project(name: str, instructions: str = ""):
    return _call("POST", "/projects", json={"name": name, "instructions": instructions}, timeout=10)


def update_project(project_id: int, name: str | None = None, instructions: str | None = None):
    return _call("PATCH", f"/projects/{project_id}", json={"name": name, "instructions": instructions}, timeout=10)


def delete_project(project_id: int):
    return _call("DELETE", f"/projects/{project_id}", timeout=15)


def add_to_project(project_id: int, video_id: str):
    return _call("POST", f"/projects/{project_id}/videos", json={"video_id": video_id}, timeout=15)


def remove_from_project(project_id: int, video_id: str):
    return _call("DELETE", f"/projects/{project_id}/videos/{video_id}", timeout=15)


def discover(prompt: str, project_id: int | None, language: str):
    return _call("POST", "/discover", json={"prompt": prompt, "project_id": project_id, "language": language}, timeout=120)


def delete_video(video_id: str):
    return _call("DELETE", f"/videos/{video_id}", timeout=30)


def ingest(url_or_id: str, language: str | None, project_id: int | None = None):
    return _call("POST", "/ingest", json={"url_or_id": url_or_id, "language": language, "project_id": project_id},
                 timeout=600)


def ingest_file(url_or_id: str, language: str, filename: str, content: bytes, title: str | None = None,
                project_id: int | None = None):
    data = {"url_or_id": url_or_id, "language": language}
    if project_id is not None:
        data["project_id"] = str(project_id)
    if title:
        data["title"] = title
    return _call("POST", "/ingest", data=data, files={"file": (filename, content)}, timeout=600)


def submit_jobs(items: list[dict], project_id: int | None):
    """items: [{url_or_id, language, title}]. Returns the queued jobs immediately."""
    return _call("POST", "/ingest/jobs", json={"items": items, "project_id": project_id}, timeout=30)


def jobs(project_id: int | None):
    return _call("GET", "/ingest/jobs", params={"project_id": project_id} if project_id is not None else None,
                 timeout=10)


def ask(video_id: str | None, question: str, question_lang: str | None, project_id: int | None = None):
    return _call("POST", "/ask", json={"video_id": video_id, "project_id": project_id, "question": question,
                                       "question_lang": question_lang})


def feedback(request_id: str, value: int):
    return _call("POST", "/feedback", json={"request_id": request_id, "value": value}, timeout=15)


def summary(video_id: str):
    return _call("POST", "/summary", json={"video_id": video_id}, timeout=180)


def eval_latest():
    return _call("GET", "/eval/latest", timeout=60)
