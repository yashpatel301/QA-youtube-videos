"""Backfill 21 days of realistic traffic into `requests` (is_simulated = true).

- Eval questions + 2 LLM paraphrases each.
- v1_translate on days 1-10, v2_multilingual from day 11.
- Planted regression on days 15-17 (top_k = 1) so the report shows a dip and recovery.
- Each answer is judged (judge_score), and thumbs feedback is sampled, correlated with the judge.

Runs the pipeline in-process (inside the api container) so it can set created_at.

    python scripts/simulate_traffic.py [--per-day 20] [--days 21] [--seed 42] [--clear]
"""

import argparse
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.judge import score_answer  # noqa: E402
from eval.run import load_questions  # noqa: E402
from tubeqa.config import load_config  # noqa: E402
from tubeqa.db import execute, fetch_all  # noqa: E402
from tubeqa.errors import TubeQAError  # noqa: E402
from tubeqa.generation import llm, prompts  # noqa: E402
from tubeqa.logging import set_feedback, set_judge_score  # noqa: E402
from tubeqa.pipeline import ask  # noqa: E402

PARA_CACHE = Path(__file__).resolve().parent.parent / "eval" / "paraphrases.json"


def paraphrases(questions: list[dict], model: str) -> dict[str, list[str]]:
    cache = json.loads(PARA_CACHE.read_text()) if PARA_CACHE.exists() else {}
    for q in questions:
        if q["id"] not in cache:
            try:
                out = llm.chat(model, prompts.paraphrase_messages(q["question"]), json_mode=True, temperature=0.8).json()
                cache[q["id"]] = [p for p in out.get("paraphrases", []) if isinstance(p, str)][:2]
            except TubeQAError:
                cache[q["id"]] = []
    PARA_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    return cache


def main(per_day: int, days: int, seed: int, clear: bool) -> None:
    rng = random.Random(seed)
    questions = load_questions()
    known = {r["video_id"] for r in fetch_all("SELECT video_id FROM videos")}
    questions = [q for q in questions if q["video_id"] in known]
    if not questions:
        raise SystemExit("No eval questions with ingested videos.")
    if clear:
        n = execute("DELETE FROM requests WHERE is_simulated")
        print(f"Cleared {n} simulated requests.")

    v1, v2 = load_config("v1_translate"), load_config("v2_multilingual")
    regression = v2.model_copy(update={"top_k": 1})
    paras = paraphrases(questions, v2.helper_model)
    pool = [(q, q["question"]) for q in questions] + [(q, p) for q in questions for p in paras.get(q["id"], [])]

    start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days)
    total = 0
    for day in range(1, days + 1):
        cfg = v1 if day <= 10 else (regression if 15 <= day <= 17 else v2)
        n_today = max(1, int(rng.gauss(per_day, per_day * 0.25)))
        for _ in range(n_today):
            q, text = rng.choice(pool)
            ts = start + timedelta(days=day - 1, seconds=rng.randint(8 * 3600, 22 * 3600))
            try:
                res = ask(q["video_id"], text, q["question_lang"], cfg=cfg, created_at=ts, is_simulated=True)
                correct, _ = score_answer({**q, "question": text}, res["answer"], res["refused"])
            except TubeQAError as e:
                print(f"  skip ({e.message})")
                continue
            set_judge_score(res["request_id"], 1.0 if correct else 0.0)
            if rng.random() < 0.35:  # ~a third of users leave feedback
                p_up = 0.85 if correct else 0.2
                set_feedback(res["request_id"], 1 if rng.random() < p_up else -1)
            total += 1
        label = "REGRESSION top_k=1" if 15 <= day <= 17 else cfg.name
        print(f"day {day:>2} {ts.date()}  {n_today:>3} requests  [{label}]")
    print(f"\nInserted {total} simulated requests.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-day", type=int, default=20)
    p.add_argument("--days", type=int, default=21)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--clear", action="store_true", help="delete previous simulated rows first")
    a = p.parse_args()
    main(a.per_day, a.days, a.seed, a.clear)
