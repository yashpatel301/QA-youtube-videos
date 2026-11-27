"""Discover: find YouTube videos with usable captions for a learning goal, so they can be added to a project.

1. The helper LLM turns the request into 2 search queries (falls back to the request itself).
2. yt-dlp runs a flat YouTube search (no API key needed).
3. Each candidate's caption tracks are checked in parallel; videos without captions are dropped,
   since TubeQA can only index videos that have a transcript.
"""

from concurrent.futures import ThreadPoolExecutor

from tubeqa import projects
from tubeqa.config import SUPPORTED_LANGS, load_config
from tubeqa.db import fetch_all
from tubeqa.errors import TubeQAError
from tubeqa.generation import llm, prompts
from tubeqa.ingest import transcripts
from tubeqa.lang import base_lang

MIN_S, MAX_S = 120, 3 * 3600  # skip shorts and very long streams


def search_youtube(query: str, n: int = 10) -> list[dict]:
    from yt_dlp import YoutubeDL

    opts = {"quiet": True, "no_warnings": True, "extract_flat": True, "skip_download": True}
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)
    except Exception as e:
        raise TubeQAError(f"YouTube search failed ({type(e).__name__}). Try again in a moment.", status=502) from e
    out = []
    for e in info.get("entries") or []:
        vid, dur = e.get("id"), e.get("duration")
        if not vid or len(vid) != 11 or not dur or not (MIN_S <= dur <= MAX_S):
            continue
        out.append({"video_id": vid, "title": e.get("title") or vid, "channel": e.get("channel") or e.get("uploader"),
                    "duration_s": int(dur), "views": e.get("view_count")})
    return out


def _queries(request: str, lang: str, project: dict | None) -> list[str]:
    cfg = load_config()
    try:
        res = llm.chat(cfg.helper_model, prompts.discover_messages(
            request, lang, project["name"] if project else "", project["instructions"] if project else ""),
            json_mode=True, max_tokens=200)
        qs = [q.strip() for q in res.json().get("queries", []) if isinstance(q, str) and q.strip()]
    except TubeQAError as e:
        print(f"discover: query generation failed, searching for the request as written ({e.message})")
        qs = []
    return (qs or [request])[:2]


def _captions(video_id: str) -> list[dict]:
    try:
        return transcripts.list_languages(video_id)
    except TubeQAError:
        return []


def _pick_track(tracks: list[dict], lang: str) -> tuple[str | None, bool]:
    """Best caption language for this video: the wanted language if present (manual over auto), else any supported one."""
    supported = [t for t in tracks if base_lang(t["code"]) in SUPPORTED_LANGS]
    for want in [lang] + [t["code"] for t in supported]:
        for generated in (False, True):
            for t in supported:
                if base_lang(t["code"]) == base_lang(want) and t["generated"] == generated:
                    return base_lang(t["code"]), not generated
    return None, False


def discover(request: str, project_id: int | None = None, lang: str = "en", n: int = 8) -> dict:
    request = (request or "").strip()
    if len(request) < 3:
        raise TubeQAError("Describe what you want to learn, in a few words.")
    if lang not in SUPPORTED_LANGS:
        lang = "en"
    project = projects.get_project(project_id) if project_id is not None else None
    queries = _queries(request, lang, project)

    # Interleave the result lists of the queries, de-duplicated, keeping YouTube's ranking
    lists = [search_youtube(q, 10) for q in queries]
    seen, candidates = set(), []
    for i in range(max(len(x) for x in lists) if lists else 0):
        for lst in lists:
            if i < len(lst) and lst[i]["video_id"] not in seen:
                seen.add(lst[i]["video_id"])
                candidates.append(lst[i])
    candidates = candidates[: n + 6]

    with ThreadPoolExecutor(max_workers=6) as pool:
        tracks = list(pool.map(_captions, [c["video_id"] for c in candidates]))

    in_project = set(projects.video_ids(project_id)) if project_id is not None else set()
    ids = [c["video_id"] for c in candidates]
    in_library = {r["video_id"] for r in fetch_all("SELECT video_id FROM videos WHERE video_id = ANY(:v)", v=ids)}

    results = []
    for rank, (c, tr) in enumerate(zip(candidates, tracks, strict=True)):
        cap_lang, manual = _pick_track(tr, lang)
        if not cap_lang:
            continue
        results.append(c | {
            "rank": rank,
            "caption_lang": cap_lang,
            "caption_manual": manual,
            "matches_lang": cap_lang == lang,
            "thumbnail": f"https://i.ytimg.com/vi/{c['video_id']}/mqdefault.jpg",
            "url": f"https://www.youtube.com/watch?v={c['video_id']}",
            "in_project": c["video_id"] in in_project,
            "in_library": c["video_id"] in in_library,
        })
    results.sort(key=lambda r: (not r["matches_lang"], r["rank"]))
    return {"queries": queries, "results": results[:n]}
