"""Fetch transcripts from YouTube (or parse uploaded .srt/.vtt) and cache them in the DB."""

import json
import re

from sqlalchemy import text

from tubeqa.db import fetch_one
from tubeqa.errors import TubeQAError
from tubeqa.lang import base_lang

ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
URL_RE = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/|/v/)([A-Za-z0-9_-]{11})")


def parse_video_id(url_or_id: str) -> str:
    s = (url_or_id or "").strip()
    if ID_RE.match(s):
        return s
    m = URL_RE.search(s)
    if m:
        return m.group(1)
    raise TubeQAError("That doesn't look like a YouTube URL or video ID.")


def _friendly_error(e: Exception) -> TubeQAError:
    name = type(e).__name__
    messages = {
        "TranscriptsDisabled": "Captions are disabled for this video.",
        "NoTranscriptFound": "No transcript is available in the requested language.",
        "VideoUnavailable": "This video is unavailable.",
        "VideoUnplayable": "This video can't be played (it may be private or region-locked).",
        "AgeRestricted": "This video is age-restricted, so its transcript can't be fetched.",
        "InvalidVideoId": "That video ID is not valid.",
        "RequestBlocked": "YouTube blocked the transcript request from this network. "
        "Upload a .srt or .vtt subtitle file instead.",
        "IpBlocked": "YouTube blocked the transcript request from this network. "
        "Upload a .srt or .vtt subtitle file instead.",
    }
    return TubeQAError(messages.get(name, f"Could not fetch the transcript ({name})."), status=422)


def list_languages(video_id: str) -> list[dict]:
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        tl = YouTubeTranscriptApi().list(video_id)
    except Exception as e:
        raise _friendly_error(e) from e
    return [{"code": t.language_code, "name": t.language, "generated": t.is_generated} for t in tl]


def fetch_from_youtube(video_id: str, language: str | None = None) -> tuple[str, list[dict]]:
    """Return (language_code, segments). Prefers manual captions over auto-generated ones."""
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        tl = YouTubeTranscriptApi().list(video_id)
        available = list(tl)
        if not available:
            raise TubeQAError("This video has no transcripts.", status=422)
        if language:
            wanted = [c for c in {t.language_code for t in available} if base_lang(c) == language] or [language]
            try:
                tr = tl.find_manually_created_transcript(wanted)
            except Exception:
                tr = tl.find_generated_transcript(wanted)
        else:
            manual = [t for t in available if not t.is_generated]
            tr = manual[0] if manual else available[0]
        segments = tr.fetch().to_raw_data()
    except TubeQAError:
        raise
    except Exception as e:
        raise _friendly_error(e) from e
    return base_lang(tr.language_code), segments


# ---------- subtitle file fallback ----------

TIME_RE = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _to_seconds(ts: str) -> float:
    m = TIME_RE.search(ts)
    if not m:
        raise ValueError(ts)
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_subtitles(content: str) -> list[dict]:
    """Parse .srt or .vtt text into [{text, start, duration}]."""
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    segments, prev_text = [], None
    for block in re.split(r"\n\s*\n", content):
        lines = [ln.strip() for ln in block.strip().split("\n") if ln.strip()]
        timing = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing is None:
            continue
        start_raw, end_raw = lines[timing].split("-->")[:2]
        try:
            start, end = _to_seconds(start_raw), _to_seconds(end_raw)
        except ValueError:
            continue
        body = " ".join(re.sub(r"<[^>]+>", "", ln) for ln in lines[timing + 1 :]).strip()
        if body and body != prev_text:  # VTT auto-captions often repeat lines
            segments.append({"text": body, "start": start, "duration": max(0.0, end - start)})
            prev_text = body
    if not segments:
        raise TubeQAError("Could not read any captions from that subtitle file.")
    return segments


# ---------- cache ----------

def get_cached(video_id: str, language: str | None = None) -> tuple[str, list[dict]] | None:
    if language:
        row = fetch_one("SELECT language, raw_json FROM transcripts WHERE video_id=:v AND language=:l",
                        v=video_id, l=language)
    else:
        row = fetch_one("SELECT language, raw_json FROM transcripts WHERE video_id=:v LIMIT 1", v=video_id)
    return (row["language"], row["raw_json"]) if row else None


def save_transcript(conn, video_id: str, language: str, segments: list[dict]) -> None:
    conn.execute(
        text("""INSERT INTO transcripts (video_id, language, raw_json) VALUES (:v, :l, CAST(:j AS jsonb))
                ON CONFLICT (video_id, language) DO UPDATE SET raw_json = EXCLUDED.raw_json"""),
        {"v": video_id, "l": language, "j": json.dumps(segments, ensure_ascii=False)},
    )
