"""TubeQA HTTP API."""

import threading
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from tubeqa import db, jobs, pipeline, projects
from tubeqa.config import SUPPORTED_LANGS, get_settings, list_configs, load_config
from tubeqa.discover import discover as discover_videos
from tubeqa.errors import TubeQAError
from tubeqa.generation.llm import key_configured
from tubeqa.ingest import service, transcripts
from tubeqa.logging import set_feedback


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        db.migrate()
    except Exception as e:  # DB not up yet: /health will report it; migrations run on the next start
        print(f"Migrations skipped: {type(e).__name__}: {e}")
    # Load the embedding model now, in the background, so the first question or video does not wait for it
    threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    yield


def _warm_up() -> None:
    try:
        from tubeqa.ingest.embed import embed_query

        embed_query("warm up", load_config().embedding_model)
    except Exception as e:
        print(f"Model warm-up skipped: {type(e).__name__}: {e}")


app = FastAPI(title="TubeQA API", version="0.2.0", lifespan=lifespan)


@app.exception_handler(TubeQAError)
async def tubeqa_error_handler(_: Request, exc: TubeQAError):
    return JSONResponse(status_code=exc.status, content={"detail": exc.message})


@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception):
    # Never leak stack traces to clients; details stay in the server log.
    traceback.print_exception(exc)
    return JSONResponse(status_code=500, content={"detail": f"Unexpected server error ({type(exc).__name__})."})


def _cfg(name: str | None):
    try:
        return load_config(name)
    except ValueError as e:
        raise TubeQAError(str(e)) from e


class IngestBody(BaseModel):
    url_or_id: str
    language: str | None = None
    project_id: int | None = None


class AskBody(BaseModel):
    video_id: str | None = Field(None, description="Ask about one video; omit to ask across the project")
    project_id: int | None = None
    question: str = Field(min_length=1, max_length=2000)
    question_lang: str | None = None


class JobItem(BaseModel):
    url_or_id: str
    language: str | None = None
    title: str = ""


class JobsBody(BaseModel):
    items: list[JobItem] = Field(min_length=1, max_length=25)
    project_id: int | None = None


class ProjectBody(BaseModel):
    name: str
    instructions: str = ""


class ProjectPatch(BaseModel):
    name: str | None = None
    instructions: str | None = None


class ProjectVideoBody(BaseModel):
    video_id: str


class DiscoverBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    project_id: int | None = None
    language: str = "en"


class FeedbackBody(BaseModel):
    request_id: str
    value: int = Field(description="1 = helpful, -1 = not helpful")


class SummaryBody(BaseModel):
    video_id: str
    language: str | None = None


@app.get("/health")
def health():
    db_ok = db.ping()
    return {
        "status": "ok" if db_ok and key_configured() else "degraded",
        "db": db_ok,
        "llm_key": key_configured(),
        "active_config": get_settings().active_config,
        "configs": list_configs(),
        "languages": SUPPORTED_LANGS,
    }


@app.get("/videos")
def videos(project_id: int | None = None):
    return service.list_videos(project_id)


@app.get("/projects")
def list_projects():
    return projects.list_projects()


@app.post("/projects")
def create_project(body: ProjectBody):
    return projects.create_project(body.name, body.instructions)


@app.get("/projects/{project_id}")
def get_project(project_id: int):
    return projects.get_project(project_id)


@app.patch("/projects/{project_id}")
def update_project(project_id: int, body: ProjectPatch):
    return projects.update_project(project_id, body.name, body.instructions)


@app.delete("/projects/{project_id}")
def delete_project(project_id: int):
    projects.delete_project(project_id)
    return {"deleted": project_id}


@app.post("/projects/{project_id}/videos")
def add_project_video(project_id: int, body: ProjectVideoBody):
    if not service.get_video(body.video_id):
        raise TubeQAError("Video not found. Ingest it first.", status=404)
    projects.add_video(project_id, body.video_id)
    return {"ok": True}


@app.delete("/projects/{project_id}/videos/{video_id}")
def remove_project_video(project_id: int, video_id: str):
    if not projects.remove_video(project_id, video_id):
        raise TubeQAError("That video is not in this project.", status=404)
    return {"removed": video_id}


@app.post("/discover")
def discover(body: DiscoverBody):
    return discover_videos(body.prompt, body.project_id, body.language)


@app.delete("/videos/{video_id}")
def delete_video(video_id: str):
    if not service.delete_video(video_id):
        raise TubeQAError("Video not found.", status=404)
    return {"deleted": video_id}


@app.post("/ingest")
async def ingest(request: Request):
    """JSON {url_or_id, language?} or multipart (url_or_id, language, file=.srt/.vtt, title?)."""
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        language = (form.get("language") or "").strip()
        if upload is None or not language:
            raise TubeQAError("A subtitle upload needs a file and a language.")
        if not upload.filename.lower().endswith((".srt", ".vtt")):
            raise TubeQAError("Only .srt and .vtt files are supported.")
        content = (await upload.read()).decode("utf-8", errors="replace")
        pid = form.get("project_id")
        return service.ingest_subtitle_file(form.get("url_or_id", ""), language, content,
                                            title=form.get("title") or None, project_id=int(pid) if pid else None)
    try:
        body = IngestBody(**(await request.json()))
    except Exception as e:
        raise TubeQAError("Send JSON like {\"url_or_id\": \"...\"}.") from e
    return service.ingest_youtube(body.url_or_id, body.language or None, project_id=body.project_id)


@app.post("/ingest/jobs")
def submit_ingest_jobs(body: JobsBody):
    """Queue videos for background indexing; returns immediately. Poll GET /ingest/jobs for progress."""
    if body.project_id is not None:
        projects.get_project(body.project_id)
    items = [(transcripts.parse_video_id(i.url_or_id), i) for i in body.items]  # validate all before queueing any
    return [jobs.submit(vid, i.language, body.project_id, i.title) for vid, i in items]


@app.get("/ingest/jobs")
def list_ingest_jobs(project_id: int | None = None):
    return jobs.list_jobs(project_id)


@app.post("/ask")
def ask(body: AskBody):
    return pipeline.ask(body.video_id, body.question, body.question_lang, project_id=body.project_id)


@app.post("/feedback")
def feedback(body: FeedbackBody):
    if body.value not in (1, -1):
        raise TubeQAError("value must be 1 or -1.")
    if not set_feedback(body.request_id, body.value):
        raise TubeQAError("Request not found.", status=404)
    return {"ok": True}


@app.post("/summary")
def summary(body: SummaryBody):
    return pipeline.summarize(body.video_id, lang=body.language)


@app.get("/eval/latest")
def eval_latest():
    from eval.compare import latest_report

    return latest_report()
