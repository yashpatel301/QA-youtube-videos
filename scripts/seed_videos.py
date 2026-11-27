"""Pre-ingest the demo library through POST /ingest.

Run from your laptop (`make seed`): YouTube blocks many cloud IPs.
"""

import os
import sys

import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")

# Verified 2026-11: each has captions in the listed language.
VIDEOS = [
    # English (manual captions)
    {"video_id": "aircAruvnKk", "language": "en"},  # 3Blue1Brown: But what is a neural network?
    {"video_id": "IHZwWFHWa-w", "language": "en"},  # 3Blue1Brown: Gradient descent
    {"video_id": "Ilg3gGewQ5U", "language": "en"},  # 3Blue1Brown: Backpropagation, intuitively
    {"video_id": "wjZofJX0v4M", "language": "en"},  # 3Blue1Brown: Transformers
    {"video_id": "eMlx5fFNoYc", "language": "en"},  # 3Blue1Brown: Attention in transformers
    {"video_id": "HZGCoVF3YvM", "language": "en"},  # 3Blue1Brown: Bayes theorem
    {"video_id": "spUNpyF58BY", "language": "en"},  # 3Blue1Brown: Fourier transform
    {"video_id": "FgakZw6K1QQ", "language": "en"},  # StatQuest: PCA step-by-step
    # Spanish (auto-generated captions only: useful for the "transcript quality" failure category)
    {"video_id": "MRIv2IwFTPg", "language": "es"},  # DotCSV: ¿Qué es una Red Neuronal? Parte 1
    {"video_id": "uwbHOpp9xkc", "language": "es"},  # DotCSV: ¿Qué es una Red Neuronal? Parte 2
    # TODO: add 1 more Spanish (manual captions), 3 Hindi, 2 French/German/Portuguese videos, 8-25 min each.
]


PROJECT = "Deep learning basics"


def _project_id() -> int:
    """The demo project, created on first run."""
    projects = requests.get(f"{API_URL}/projects", timeout=15).json()
    for p in projects:
        if p["name"] == PROJECT:
            return p["project_id"]
    return requests.post(f"{API_URL}/projects", json={"name": PROJECT}, timeout=15).json()["project_id"]


def main() -> int:
    failures = 0
    try:
        pid = _project_id()
    except requests.RequestException as e:
        print(f"API not reachable ({type(e).__name__}). Is `make up` running?")
        return 1
    for v in VIDEOS:
        try:
            r = requests.post(f"{API_URL}/ingest", json={"url_or_id": v["video_id"], "language": v["language"],
                                                        "project_id": pid}, timeout=600)
            data = r.json()
        except requests.RequestException as e:
            print(f"FAIL {v['video_id']}: API not reachable ({type(e).__name__}). Is `make up` running?")
            return 1
        if r.ok:
            tag = "cached" if data.get("already_ingested") else "ingested"
            print(f"ok   {v['video_id']} [{data['language']}] {data['n_chunks']:>3} chunks  {tag}  {data['title']}")
        else:
            failures += 1
            print(f"FAIL {v['video_id']}: {data.get('detail')}")
    print(f"\nDone: {len(VIDEOS) - failures} ok, {failures} failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
