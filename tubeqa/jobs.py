"""Background ingest jobs, so adding videos never blocks the UI.

One worker thread processes the queue in order: indexing is CPU-bound (bge-m3 on CPU), so running
several at once would not finish any sooner. Jobs live in memory; this is a single-process, localhost app.
A video is attached to its project only once it is fully indexed, so it never shows up half-ready.
"""

import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

from tubeqa.errors import TubeQAError
from tubeqa.ingest import service

KEEP_FINISHED_S = 30 * 60  # finished jobs stay visible for 30 minutes


@dataclass
class Job:
    job_id: str
    video_id: str
    title: str
    project_id: int | None
    language: str | None
    status: str = "queued"  # queued | fetching | indexing | done | error
    done: int = 0           # passages indexed so far
    total: int = 0          # passages in the video (known once chunked)
    message: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None


_jobs: dict[str, Job] = {}
_queue: "queue.Queue[str]" = queue.Queue()
_lock = threading.Lock()
_worker: threading.Thread | None = None


def _run() -> None:
    while True:
        job = _jobs.get(_queue.get())
        if job is None:
            continue

        def progress(stage: str, done: int = 0, total: int = 0, job=job) -> None:
            job.status, job.done, job.total = stage, done, total

        try:
            res = service.ingest_youtube(job.video_id, job.language, project_id=job.project_id, progress=progress)
            job.title = res.get("title") or job.title
            job.done = job.total = res["n_chunks"]
            job.status = "done"
        except TubeQAError as e:
            job.status, job.message = "error", e.message
        except Exception as e:  # keep the worker alive whatever happens
            job.status, job.message = "error", f"Unexpected error ({type(e).__name__})."
        job.finished_at = time.time()


def _ensure_worker() -> None:
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run, name="ingest-worker", daemon=True)
            _worker.start()


def submit(video_id: str, language: str | None, project_id: int | None, title: str = "") -> dict:
    """Queue a video. A video already queued or running for the same project returns that job instead."""
    _ensure_worker()
    with _lock:
        for j in _jobs.values():
            if j.video_id == video_id and j.project_id == project_id and j.status in ("queued", "fetching", "indexing"):
                return asdict(j)
        job = Job(job_id=uuid.uuid4().hex, video_id=video_id, title=title or video_id,
                  project_id=project_id, language=language)
        _jobs[job.job_id] = job
    _queue.put(job.job_id)
    return asdict(job)


def list_jobs(project_id: int | None = None) -> list[dict]:
    now = time.time()
    with _lock:
        for jid in [k for k, j in _jobs.items() if j.finished_at and now - j.finished_at > KEEP_FINISHED_S]:
            del _jobs[jid]
        jobs = [j for j in _jobs.values() if project_id is None or j.project_id == project_id]
    return [asdict(j) for j in sorted(jobs, key=lambda j: j.created_at)]
