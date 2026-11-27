"""Draft eval questions from ingested videos with an LLM, for HAND REVIEW.

    python -m eval.draft_questions [--per-video 5] [--model groq/openai/gpt-oss-20b]

Writes eval/questions_draft.jsonl. Review and fix every line (question wording, gold answer,
gold_start_s / gold_end_s), add unanswerable questions (answerable: false), then save the reviewed
set as eval/questions.jsonl. The mix to aim for: ~60 same-language, ~25 cross-language, ~15 unanswerable.
"""

import argparse
import json
import random
from pathlib import Path

from tubeqa.config import SUPPORTED_LANGS, load_config
from tubeqa.db import fetch_all
from tubeqa.generation import llm, prompts

OUT = Path(__file__).parent / "questions_draft.jsonl"


def main(per_video: int, model: str, cross_share: float, seed: int) -> None:
    rng = random.Random(seed)
    cfg = load_config()
    videos = fetch_all("SELECT video_id, language FROM videos ORDER BY video_id")
    if not videos:
        raise SystemExit("No videos ingested. Run `make seed` first.")
    rows, n = [], 0
    for v in videos:
        chunks = fetch_all("SELECT start_s, end_s, text FROM chunks WHERE video_id=:v AND chunker=:c ORDER BY idx",
                           v=v["video_id"], c=cfg.chunker)
        # skip intro/outro, spread picks across the video
        body = chunks[1:-1] or chunks
        picks = sorted(rng.sample(range(len(body)), min(per_video, len(body))))
        for i in picks:
            ch = body[i]
            q_lang = v["language"]
            if rng.random() < cross_share:
                q_lang = rng.choice([lang for lang in SUPPORTED_LANGS if lang != v["language"]])
            out = llm.chat(model, prompts.draft_messages(ch["text"], q_lang), json_mode=True, temperature=0.7).json()
            n += 1
            rows.append({
                "id": f"q{n:03d}", "video_id": v["video_id"], "video_lang": v["language"],
                "question": out.get("question", ""), "question_lang": q_lang, "answerable": True,
                "gold_answer": out.get("gold_answer", ""), "gold_start_s": round(ch["start_s"]),
                "gold_end_s": round(ch["end_s"]), "human_label_v1": None, "reviewed": False,
            })
        print(f"{v['video_id']}: {len(picks)} drafted")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"\nWrote {len(rows)} drafts to {OUT}. Review every one, add ~15 unanswerable questions, "
          "then save as eval/questions.jsonl.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-video", type=int, default=5)
    p.add_argument("--model", default="groq/openai/gpt-oss-20b")
    p.add_argument("--cross-share", type=float, default=0.3, help="share of questions asked in another language")
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    main(a.per_video, a.model, a.cross_share, a.seed)
