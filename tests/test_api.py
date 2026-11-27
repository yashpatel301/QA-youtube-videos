"""API happy path against the real Postgres, using the offline fake models (configs/test_fake.yaml)."""

import pytest
from fastapi.testclient import TestClient

from tubeqa import db

pytestmark = pytest.mark.skipif(not db.ping(), reason="Postgres not reachable (run `make up`)")

VIDEO_ID = "tEsTvId0001"
SRT = """1
00:00:01,000 --> 00:00:20,000
Photosynthesis is how plants turn sunlight into chemical energy.

2
00:01:10,000 --> 00:01:30,000
Chlorophyll in the leaves absorbs mostly red and blue light.

3
00:02:20,000 --> 00:02:40,000
The Calvin cycle uses carbon dioxide to build sugars.
"""


@pytest.fixture(scope="module")
def client():
    from api.main import app

    with TestClient(app) as c:
        yield c
        c.delete(f"/videos/{VIDEO_ID}")
        db.execute("DELETE FROM requests WHERE video_id = :v", v=VIDEO_ID)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["db"] is True
    assert r.json()["active_config"] == "test_fake"


def test_ingest_ask_feedback(client):
    r = client.post("/ingest", data={"url_or_id": VIDEO_ID, "language": "en", "title": "Test video"},
                    files={"file": ("t.srt", SRT.encode())})
    assert r.status_code == 200, r.text
    assert r.json()["n_chunks"] >= 2
    assert any(v["video_id"] == VIDEO_ID for v in client.get("/videos").json())

    r = client.post("/ask", json={"video_id": VIDEO_ID, "question": "What does chlorophyll absorb in the leaves?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert not body["refused"]
    assert body["citations"] and "start_s" in body["citations"][0]
    assert body["question_lang"] == "en"

    row = db.fetch_one("SELECT refused, config_version FROM requests WHERE request_id = CAST(:r AS uuid)",
                       r=body["request_id"])
    assert row == {"refused": False, "config_version": "test_fake"}

    assert client.post("/feedback", json={"request_id": body["request_id"], "value": 1}).status_code == 200
    fb = db.fetch_one("SELECT feedback FROM requests WHERE request_id = CAST(:r AS uuid)", r=body["request_id"])
    assert fb["feedback"] == 1


def test_off_topic_is_refused(client):
    r = client.post("/ask", json={"video_id": VIDEO_ID, "question": "Who won football yesterday?"})
    assert r.status_code == 200
    assert r.json()["refused"] is True
    assert r.json()["citations"] == []


def test_errors_are_clean(client):
    r = client.post("/ask", json={"video_id": "nOtInGeStEd", "question": "hi"})
    assert r.status_code == 404
    assert r.json() == {"detail": "This video hasn't been ingested yet."}
    r = client.post("/ingest", json={"url_or_id": "not a url"})
    assert r.status_code == 400
    assert "YouTube URL" in r.json()["detail"]
    assert client.post("/feedback", json={"request_id": "00000000-0000-0000-0000-000000000000", "value": 2}).status_code == 400


def test_projects_scope_and_instructions(client):
    vid = VIDEO_ID  # ingested by test_ingest_ask_feedback
    p = client.post("/projects", json={"name": "Test project", "instructions": "Be brief."}).json()
    pid = p["project_id"]
    try:
        assert client.post(f"/projects/{pid}/videos", json={"video_id": vid}).status_code == 200
        assert [v["video_id"] for v in client.get("/videos", params={"project_id": pid}).json()] == [vid]
        r = client.post("/ask", json={"video_id": None, "project_id": pid,
                                      "question": "What does chlorophyll absorb in the leaves?"}).json()
        assert r["scope"] == "project" and r["citations"] and r["citations"][0]["video_id"] == vid
        assert client.patch(f"/projects/{pid}", json={"name": "Renamed"}).json()["name"] == "Renamed"
        assert client.post("/projects", json={"name": "  "}).status_code == 400
        assert client.delete(f"/projects/{pid}/videos/{vid}").status_code == 200
        empty = client.post("/ask", json={"project_id": pid, "question": "anything?"})
        assert empty.status_code == 404 and "no videos" in empty.json()["detail"]
    finally:
        client.delete(f"/projects/{pid}")
    assert client.get(f"/projects/{pid}").status_code == 404
