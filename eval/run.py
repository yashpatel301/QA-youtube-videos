"""Run the eval set through one config and store results in eval_runs / eval_items.

    python -m eval.run --config v2_multilingual [--limit 10] [--notes "..."]
"""

import argparse
import json
import uuid
from pathlib import Path

from eval import metrics
from eval.judge import score_answer
from tubeqa.config import load_config
from tubeqa.db import execute, fetch_all
from tubeqa.errors import TubeQAError
from tubeqa.pipeline import ask

QUESTIONS_PATH = Path(__file__).parent / "questions.jsonl"
REQUIRED = {"id", "video_id", "video_lang", "question", "question_lang", "answerable"}


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Draft questions with `make draft`, review them, then save here.")
    qs = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        q = json.loads(line)
        missing = REQUIRED - q.keys()
        if missing:
            raise SystemExit(f"{path.name} line {n}: missing {sorted(missing)}")
        if q["answerable"] and (q.get("gold_start_s") is None or not q.get("gold_answer")):
            raise SystemExit(f"{path.name} line {n}: answerable questions need gold_answer and gold_start_s/gold_end_s")
        qs.append(q)
    return qs


def evaluate_one(q: dict, cfg) -> dict:
    res = ask(q["video_id"], q["question"], q["question_lang"], cfg=cfg, log=False)
    item = {
        "question_id": q["id"], "question_lang": q["question_lang"], "video_lang": q["video_lang"],
        "answerable": q["answerable"], "refused": res["refused"], "latency_ms": res["total_ms"],
        "cost_usd": res["cost_usd"], "answer": res["answer"],
        "hit_at_5": None, "reciprocal_rank": None, "timestamp_hit": None,
    }
    if q["answerable"]:
        gs, ge = float(q["gold_start_s"]), float(q.get("gold_end_s") or q["gold_start_s"])
        item["hit_at_5"] = metrics.hit_at_k(res["retrieved"], gs, ge, k=5)
        item["reciprocal_rank"] = metrics.reciprocal_rank(res["retrieved"], gs, ge)
        item["timestamp_hit"] = metrics.timestamp_hit(res["citations"], gs, ge)
    item["judge_correct"], item["judge_reason"] = score_answer(q, res["answer"], res["refused"])
    return item


def run(config_name: str, limit: int | None = None, notes: str = "") -> str:
    cfg = load_config(config_name)
    questions = load_questions()[:limit]
    known = {r["video_id"] for r in fetch_all("SELECT video_id FROM videos")}
    skipped = [q["id"] for q in questions if q["video_id"] not in known]
    questions = [q for q in questions if q["video_id"] in known]
    if skipped:
        print(f"Skipping {len(skipped)} questions whose video isn't ingested: {', '.join(skipped[:10])}...")
    if not questions:
        raise SystemExit("No questions to run. Ingest the eval videos first (make seed).")

    run_id = str(uuid.uuid4())
    execute("INSERT INTO eval_runs (run_id, config, n_questions, notes) VALUES (CAST(:r AS uuid), :c, :n, :notes)",
            r=run_id, c=cfg.name, n=len(questions), notes=notes)
    for i, q in enumerate(questions, 1):
        try:
            item = evaluate_one(q, cfg)
        except TubeQAError as e:
            print(f"  {q['id']}: error: {e.message}")
            continue
        execute(
            """INSERT INTO eval_items (run_id, question_id, question_lang, video_lang, answerable, hit_at_5,
                   reciprocal_rank, timestamp_hit, refused, judge_correct, latency_ms, cost_usd, answer, judge_reason)
               VALUES (CAST(:run_id AS uuid), :question_id, :question_lang, :video_lang, :answerable, :hit_at_5,
                   :reciprocal_rank, :timestamp_hit, :refused, :judge_correct, :latency_ms, :cost_usd, :answer, :judge_reason)""",
            run_id=run_id, **item,
        )
        mark = "ok " if item["judge_correct"] else "BAD"
        print(f"[{i:>3}/{len(questions)}] {mark} {q['id']} ({q['question_lang']}->{q['video_lang']})")

    row = fetch_all("SELECT * FROM vw_eval_summary WHERE run_id = CAST(:r AS uuid)", r=run_id)
    if row:
        s = row[0]
        print(f"\nRun {run_id} [{cfg.name}]  recall@5={s['recall_at_5']:.3f}  mrr={s['mrr']:.3f}  "
              f"accuracy={s['answer_accuracy']:.3f}  refusal_acc={s['refusal_accuracy']:.3f}  "
              f"latency={s['avg_latency_ms']:.0f}ms")
    return run_id


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--notes", default="")
    a = p.parse_args()
    run(a.config, a.limit, a.notes)
