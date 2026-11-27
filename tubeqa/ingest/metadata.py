"""Video title/channel from YouTube oEmbed (no API key needed)."""

import requests


def fetch_metadata(video_id: str) -> dict:
    try:
        r = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
        return {"title": data.get("title") or video_id, "channel": data.get("author_name")}
    except Exception:
        return {"title": video_id, "channel": None}
