"""Time-window chunking of transcript segments, keeping start/end seconds."""

import re

TAG_RE = re.compile(r"\[[^\]]{1,30}\]|\([^)]{0,3}(?:music|applause|laughter)[^)]{0,3}\)|♪+", re.IGNORECASE)
CHUNKER_RE = re.compile(r"^time(\d+)_o(\d+)$")


def parse_chunker(name: str) -> tuple[int, int]:
    """'time60_o15' -> (60, 15)."""
    m = CHUNKER_RE.match(name)
    if not m:
        raise ValueError(f"Unsupported chunker '{name}', expected e.g. 'time60_o15'")
    window, overlap = int(m.group(1)), int(m.group(2))
    if overlap >= window:
        raise ValueError("overlap must be smaller than window")
    return window, overlap


def clean_text(text: str) -> str:
    text = TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def chunk_segments(segments: list[dict], chunker: str = "time60_o15") -> list[dict]:
    """Group segments ({text, start, duration}) into overlapping time windows.

    A segment belongs to a window if its start time falls inside [w_start, w_start + window).
    Windows advance by (window - overlap). Empty windows are skipped.
    """
    window, overlap = parse_chunker(chunker)
    step = window - overlap
    segs = [
        {"text": clean_text(s["text"]), "start": float(s["start"]), "end": float(s["start"]) + float(s.get("duration", 0))}
        for s in segments
    ]
    segs = [s for s in segs if s["text"]]
    if not segs:
        return []

    last_start = max(s["start"] for s in segs)
    chunks, w_start = [], 0.0
    while w_start <= last_start:
        inside = [s for s in segs if w_start <= s["start"] < w_start + window]
        if inside:
            chunks.append(
                {
                    "idx": len(chunks),
                    "start_s": inside[0]["start"],
                    "end_s": max(s["end"] for s in inside),
                    "text": " ".join(s["text"] for s in inside),
                }
            )
        w_start += step
    return chunks
