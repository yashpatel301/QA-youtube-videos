"""Ingest orchestration: transcript -> videos row -> chunks -> embeddings."""

from sqlalchemy import text

from tubeqa.config import PipelineConfig, load_config
from tubeqa.db import connect, fetch_all, fetch_one, vec_literal
from tubeqa.errors import TubeQAError
from tubeqa.ingest import transcripts
from tubeqa.ingest.chunking import chunk_segments
from tubeqa.ingest.embed import embed_texts
from tubeqa.ingest.metadata import fetch_metadata


def get_video(video_id: str) -> dict | None:
    return fetch_one("SELECT * FROM videos WHERE video_id=:v", v=video_id)


_N_CHUNKS = """(SELECT count(*) FROM chunks c WHERE c.video_id = v.video_id
                 AND c.chunker = (SELECT min(chunker) FROM chunks WHERE video_id = v.video_id)) AS n_chunks"""


def list_videos(project_id: int | None = None) -> list[dict]:
    """All videos, or one project's videos in the order they were added."""
    if project_id is None:
        return fetch_all(f"SELECT v.*, {_N_CHUNKS} FROM videos v ORDER BY v.ingested_at DESC")
    return fetch_all(f"""SELECT v.*, pv.added_at, {_N_CHUNKS}
                         FROM project_videos pv JOIN videos v ON v.video_id = pv.video_id
                         WHERE pv.project_id = :p ORDER BY pv.added_at, v.title""", p=project_id)


def delete_video(video_id: str) -> bool:
    with connect() as conn:
        return conn.execute(text("DELETE FROM videos WHERE video_id=:v"), {"v": video_id}).rowcount > 0


def _store_video(video_id: str, language: str, segments: list[dict], meta: dict | None = None) -> None:
    meta = meta or fetch_metadata(video_id)
    duration = int(max((s["start"] + s.get("duration", 0) for s in segments), default=0))
    with connect() as conn:
        conn.execute(
            text("""INSERT INTO videos (video_id, title, channel, language, duration_s)
                    VALUES (:v, :t, :c, :l, :d)
                    ON CONFLICT (video_id) DO UPDATE SET title=EXCLUDED.title, channel=EXCLUDED.channel,
                        language=EXCLUDED.language, duration_s=EXCLUDED.duration_s"""),
            {"v": video_id, "t": meta["title"], "c": meta["channel"], "l": language, "d": duration},
        )
        transcripts.save_transcript(conn, video_id, language, segments)


EMBED_BATCH = 8


def ensure_index(video_id: str, cfg: PipelineConfig, progress=None) -> int:
    """Make sure chunks (for cfg.chunker) and embeddings (for cfg.embedding_model) exist. Returns n_chunks.
    progress(stage, done, total) is called as embedding batches finish (each batch is saved as it completes)."""
    video = get_video(video_id)
    if not video:
        raise TubeQAError("This video hasn't been ingested yet.", status=404)
    lang = video["language"]

    n = fetch_one("SELECT count(*) AS n FROM chunks WHERE video_id=:v AND chunker=:c", v=video_id, c=cfg.chunker)["n"]
    if n == 0:
        cached = transcripts.get_cached(video_id, lang)
        if not cached:
            raise TubeQAError("Transcript missing for this video; please re-ingest it.", status=409)
        chunks = chunk_segments(cached[1], cfg.chunker)
        if not chunks:
            raise TubeQAError("The transcript is empty after cleaning.", status=422)
        with connect() as conn:
            conn.execute(
                text("""INSERT INTO chunks (video_id, language, chunker, idx, start_s, end_s, text)
                        VALUES (:v, :l, :c, :idx, :start_s, :end_s, :text)"""),
                [{"v": video_id, "l": lang, "c": cfg.chunker, **ch} for ch in chunks],
            )
        n = len(chunks)

    missing = fetch_all(
        """SELECT c.chunk_id, c.text FROM chunks c
           LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id AND e.model = :m
           WHERE c.video_id = :v AND c.chunker = :c AND e.chunk_id IS NULL ORDER BY c.idx""",
        v=video_id, c=cfg.chunker, m=cfg.embedding_model,
    )
    batch = EMBED_BATCH if progress else max(len(missing), 1)
    for i in range(0, len(missing), batch):
        if progress:
            progress("indexing", n - len(missing) + i, n)
        part = missing[i : i + batch]
        vecs, _ = embed_texts([r["text"] for r in part], cfg.embedding_model)
        with connect() as conn:
            conn.execute(
                text("INSERT INTO embeddings (chunk_id, model, vec) VALUES (:id, :m, CAST(:vec AS vector))"),
                [{"id": r["chunk_id"], "m": cfg.embedding_model, "vec": vec_literal(v)} for r, v in zip(part, vecs, strict=True)],
            )
    return n


def _attach(video_id: str, project_id: int | None) -> None:
    if project_id is not None:
        from tubeqa import projects

        projects.add_video(project_id, video_id)


def ingest_youtube(url_or_id: str, language: str | None = None, cfg: PipelineConfig | None = None,
                   project_id: int | None = None, progress=None) -> dict:
    cfg = cfg or load_config()
    video_id = transcripts.parse_video_id(url_or_id)
    existing = get_video(video_id)  # already indexed (maybe for another project): reuse it as is
    if not existing:
        cached = transcripts.get_cached(video_id, language)
        if progress and not cached:
            progress("fetching", 0, 0)
        lang, segments = cached if cached else transcripts.fetch_from_youtube(video_id, language)
        _store_video(video_id, lang, segments)
    n = ensure_index(video_id, cfg, progress)
    _attach(video_id, project_id)
    return {**get_video(video_id), "n_chunks": n, "already_ingested": bool(existing)}


def ingest_subtitle_file(url_or_id: str, language: str, content: str, cfg: PipelineConfig | None = None,
                         title: str | None = None, project_id: int | None = None) -> dict:
    cfg = cfg or load_config()
    video_id = transcripts.parse_video_id(url_or_id)
    segments = transcripts.parse_subtitles(content)
    meta = {"title": title, "channel": None} if title else None
    delete_video(video_id)  # an upload replaces whatever was there
    _store_video(video_id, language, segments, meta)
    n = ensure_index(video_id, cfg)
    _attach(video_id, project_id)
    return {**get_video(video_id), "n_chunks": n, "already_ingested": False}
