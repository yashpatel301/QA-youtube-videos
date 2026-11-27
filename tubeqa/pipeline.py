"""ask(): detect -> (translate) -> retrieve -> refuse or answer -> log."""

import json
import re
import time
import uuid
from collections import Counter
from datetime import datetime

from tubeqa import lang as langmod
from tubeqa import projects
from tubeqa.config import SUPPORTED_LANGS, PipelineConfig, cost_usd, load_config
from tubeqa.db import execute, fetch_all, fetch_one
from tubeqa.errors import TubeQAError
from tubeqa.generation import llm, prompts
from tubeqa.ingest.embed import embed_query
from tubeqa.ingest.service import ensure_index, get_video
from tubeqa.logging import log_request
from tubeqa.retrieval.dense import dense_search
from tubeqa.retrieval.hybrid import hybrid_merge
from tubeqa.retrieval.keyword import keyword_search

# Citation labels the model sometimes leaves in the text: [C1], 【C2】, (C1, C3)
_CITE_RE = re.compile(r"\s*[\[【(]\s*C\d+(?:\s*[,;]\s*C?\d+)*\s*[\]】)]")
_BULLET_RE = re.compile(r"\s+[-•*]\s+(?=\S)")


def clean_answer(text: str) -> str:
    """Strip inline citation labels and put one-line bullet lists on separate lines."""
    text = _CITE_RE.sub("", text or "")
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    lines = []
    for line in text.splitlines():
        if re.match(r"^\s*[-•*]\s", line):  # a bullet line that may hold several items
            line = _BULLET_RE.sub("\n- ", " " + line.strip()).strip()
        lines.append(line.replace("• ", "- "))
    return "\n".join(lines).strip()


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def _public_chunk(c: dict) -> dict:
    return {"chunk_id": c["chunk_id"], "video_id": c.get("video_id"), "title": c.get("video_title"),
            "start_s": c["start_s"], "end_s": c["end_s"], "text": c["text"]}


def _scope_videos(video_id: str | None, project_id: int | None) -> list[dict]:
    if video_id:
        video = get_video(video_id)
        if not video:
            raise TubeQAError("This video hasn't been ingested yet.", status=404)
        return [video]
    if project_id is None:
        raise TubeQAError("Choose a video or a project to ask about.")
    ids = projects.video_ids(project_id)
    if not ids:
        raise TubeQAError("This project has no videos yet. Add one first.", status=404)
    return [get_video(v) for v in ids]


def ask(
    video_id: str | None,
    question: str,
    question_lang: str | None = None,
    cfg: PipelineConfig | None = None,
    log: bool = True,
    created_at: datetime | None = None,
    is_simulated: bool = False,
    project_id: int | None = None,
) -> dict:
    """Answer about one video (video_id) or across every video in a project (video_id=None, project_id).
    A project's instructions are applied in both cases."""
    t_start = time.perf_counter()
    cfg = cfg or load_config()
    question = (question or "").strip()
    if not question:
        raise TubeQAError("Please enter a question.")
    project = projects.get_project(project_id) if project_id is not None else None
    videos = _scope_videos(video_id, project_id)
    scope = "video" if video_id else "project"
    ids = [v["video_id"] for v in videos]
    titles = {v["video_id"]: v["title"] for v in videos}
    for vid in ids:
        ensure_index(vid, cfg)

    # Translation target in v1: the (most common) transcript language in scope
    video_lang = Counter(v["language"] for v in videos).most_common(1)[0][0]
    q_lang = question_lang if question_lang in SUPPORTED_LANGS else langmod.detect_language(question)
    tokens_in = tokens_out = 0
    cost = 0.0

    # 1. Optional translation of the question into the video language
    search_q = question
    if cfg.translate_question and q_lang != video_lang:
        tr = langmod.translate(question, video_lang, cfg.helper_model)
        search_q = tr.text.strip() or question
        tokens_in, tokens_out = tokens_in + tr.tokens_in, tokens_out + tr.tokens_out
        cost += cost_usd(cfg.helper_model, tr.tokens_in, tr.tokens_out)

    # 2. Hybrid retrieval
    t_ret = time.perf_counter()
    qvec, emb_tokens = embed_query(search_q, cfg.embedding_model)
    cost += cost_usd(cfg.embedding_model, emb_tokens)
    dense = dense_search(ids, qvec, cfg.embedding_model, cfg.chunker, cfg.dense_k)
    keyword = keyword_search(ids, search_q, cfg.chunker, cfg.keyword_k)
    top = hybrid_merge(dense, keyword, cfg.top_k, cfg.rrf_k)
    retrieve_ms = _ms(t_ret)
    top_score = float(dense[0]["score"]) if dense else 0.0
    for c in top:
        c["video_title"] = titles.get(c.get("video_id"))
        if len(ids) > 1:
            c["title"] = c["video_title"]  # shown to the LLM so it can tell videos apart

    # 3. Refuse early or generate
    llm_ms, cited, refused = 0, [], False
    if top_score < cfg.refusal_threshold or not top:
        refused = True
    else:
        res = llm.chat(cfg.llm_model, prompts.answer_messages(question, top, q_lang, project["instructions"] if project else ""), json_mode=True)
        llm_ms = res.ms
        tokens_in, tokens_out = tokens_in + res.tokens_in, tokens_out + res.tokens_out
        cost += cost_usd(cfg.llm_model, res.tokens_in, res.tokens_out)
        out = res.json()
        answer = clean_answer(out.get("answer") or "")
        if out.get("not_found") or not answer:
            refused = True
        else:
            labels = out.get("citations") or []
            for lab in labels:
                try:
                    i = int(str(lab).strip("[]").lstrip("Cc")) - 1
                except ValueError:
                    continue
                if 0 <= i < len(top) and top[i] not in cited:
                    cited.append(top[i])
            cited.sort(key=lambda c: (ids.index(c["video_id"]) if c.get("video_id") in ids else 0, c["start_s"]))
    if refused:
        answer = prompts.refusal_text(q_lang)

    result = {
        "request_id": str(uuid.uuid4()),
        "video_id": video_id,
        "project_id": project_id,
        "scope": scope,
        "question": question,
        "question_lang": q_lang,
        "video_lang": video_lang,
        "search_query": search_q,
        "config_version": cfg.name,
        "answer": answer,
        "refused": refused,
        "citations": [_public_chunk(c) for c in cited],
        "retrieved": [_public_chunk(c) for c in top],
        "top_score": round(top_score, 4),
        "retrieve_ms": retrieve_ms,
        "llm_ms": llm_ms,
        "total_ms": _ms(t_start),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": round(cost, 6),
    }
    if log:
        log_request(
            {k: result[k] for k in ("request_id", "video_id", "question", "question_lang", "video_lang",
                                    "project_id", "scope", "config_version", "top_score", "retrieve_ms", "llm_ms", "total_ms",
                                    "tokens_in", "tokens_out", "cost_usd", "refused", "answer")}
            | {"n_chunks": len(top), "cited_chunks": [c["chunk_id"] for c in cited]},
            created_at=created_at, is_simulated=is_simulated,
        )
    return result


def summarize(video_id: str, cfg: PipelineConfig | None = None, lang: str | None = None) -> dict:
    """5-8 timestamped bullets, cached per (video, model)."""
    cfg = cfg or load_config()
    video = get_video(video_id)
    if not video:
        raise TubeQAError("This video hasn't been ingested yet.", status=404)
    lang = lang or video["language"]
    cache_key = f"{cfg.llm_model}:{lang}"
    row = fetch_one("SELECT bullets FROM summaries WHERE video_id=:v AND model=:m", v=video_id, m=cache_key)
    if row:
        return {"video_id": video_id, "bullets": row["bullets"], "cached": True}

    ensure_index(video_id, cfg)
    chunks = fetch_all("SELECT start_s, end_s, text FROM chunks WHERE video_id=:v AND chunker=:c ORDER BY idx",
                       v=video_id, c=cfg.chunker)
    # Use non-overlapping text: every other window is enough for an outline
    res = llm.chat(cfg.llm_model, prompts.summary_messages(chunks[::2] or chunks, lang), json_mode=True, max_tokens=900)
    bullets = []
    for b in res.json().get("bullets", [])[:8]:
        try:
            bullets.append({"start_s": float(b["start_s"]), "text": str(b["text"]).strip()})
        except (KeyError, TypeError, ValueError):
            continue
    if not bullets:
        raise TubeQAError("Could not produce a summary for this video.", status=502)
    execute("""INSERT INTO summaries (video_id, model, bullets) VALUES (:v, :m, CAST(:b AS jsonb))
               ON CONFLICT (video_id, model) DO UPDATE SET bullets = EXCLUDED.bullets""",
            v=video_id, m=cache_key, b=json.dumps(bullets, ensure_ascii=False))
    return {"video_id": video_id, "bullets": bullets, "cached": False}
