"""Compare the latest eval runs of two configs with bootstrap CIs; also feeds GET /eval/latest.

    python -m eval.compare --a v1_translate --b v2_multilingual   # writes eval/results.md
"""

import argparse
import json
import math
from pathlib import Path

from eval import metrics
from eval.bootstrap import bootstrap_ci, paired_bootstrap
from tubeqa.db import fetch_all

RESULTS_MD = Path(__file__).parent / "results.md"
QUESTIONS_PATH = Path(__file__).parent / "questions.jsonl"

# metric key -> (label, column, only answerable questions?)
METRICS = {
    "recall_at_5": ("Recall@5", "hit_at_5", True),
    "mrr": ("MRR", "reciprocal_rank", True),
    "answer_accuracy": ("Answer accuracy", "judge_correct", True),
    "timestamp_hit": ("Timestamp hit", "timestamp_hit", True),
    "refusal_accuracy": ("Refusal accuracy", None, False),
    "latency_ms": ("Avg latency (ms)", "latency_ms", False),
}


def _num(x):
    if x is None:
        return None
    return float(x)


def _values(items: list[dict], key: str) -> list:
    _, col, answerable_only = METRICS[key]
    rows = [i for i in items if i["answerable"]] if answerable_only else items
    if key == "refusal_accuracy":
        return [float(metrics.refusal_correct(i["refused"], i["answerable"])) for i in rows]
    return [_num(i[col]) for i in rows]


def _clean(x):
    return None if isinstance(x, float) and math.isnan(x) else x


def latest_runs() -> list[dict]:
    return fetch_all("""SELECT DISTINCT ON (config) run_id::text AS run_id, config, created_at, n_questions
                        FROM eval_runs ORDER BY config, created_at DESC""")


def run_items(run_id: str) -> list[dict]:
    return fetch_all("SELECT * FROM eval_items WHERE run_id = CAST(:r AS uuid)", r=run_id)


def summarize_run(items: list[dict]) -> dict:
    out = {}
    for key in METRICS:
        mean, lo, hi = bootstrap_ci(_values(items, key))
        out[key] = {"mean": _clean(mean), "lo": _clean(lo), "hi": _clean(hi)}
    return out


def lang_pairs(items: list[dict]) -> list[dict]:
    groups: dict[tuple, list] = {}
    for i in items:
        groups.setdefault((i["question_lang"], i["video_lang"]), []).append(i)
    rows = []
    for (ql, vl), its in sorted(groups.items()):
        ans = [i for i in its if i["answerable"]]
        rows.append({
            "question_lang": ql, "video_lang": vl, "n": len(its),
            "answer_accuracy": _clean(sum(bool(i["judge_correct"]) for i in ans) / len(ans)) if ans else None,
            "recall_at_5": _clean(sum(bool(i["hit_at_5"]) for i in ans) / len(ans)) if ans else None,
        })
    return rows


def compare(items_a: list[dict], items_b: list[dict]) -> dict:
    a_by, b_by = {i["question_id"]: i for i in items_a}, {i["question_id"]: i for i in items_b}
    common = sorted(a_by.keys() & b_by.keys())
    a_items, b_items = [a_by[q] for q in common], [b_by[q] for q in common]
    out = {"n_common": len(common)}
    for key in METRICS:
        out[key] = {k: _clean(v) for k, v in paired_bootstrap(_values(a_items, key), _values(b_items, key)).items()}
    return out


def judge_agreement(items: list[dict], config: str) -> dict | None:
    """Agreement between judge_correct and human labels `human_label_<prefix>` in questions.jsonl."""
    if not QUESTIONS_PATH.exists():
        return None
    field = f"human_label_{config.split('_')[0]}"
    labels = {}
    for line in QUESTIONS_PATH.read_text().splitlines():
        if line.strip():
            q = json.loads(line)
            if q.get(field) is not None:
                labels[q["id"]] = bool(q[field])
    pairs = [(bool(i["judge_correct"]), labels[i["question_id"]]) for i in items if i["question_id"] in labels]
    if not pairs:
        return None
    j, h = [p[0] for p in pairs], [p[1] for p in pairs]
    return {"n": len(pairs), "agreement": metrics.agreement(j, h), "kappa": _clean(metrics.cohen_kappa(j, h))}


def latest_report(a: str | None = None, b: str | None = None) -> dict:
    runs = {r["config"]: r for r in latest_runs()}
    report = {"runs": [], "comparison": None}
    items_by_cfg = {}
    for cfg, r in runs.items():
        items = run_items(r["run_id"])
        items_by_cfg[cfg] = items
        report["runs"].append({
            **r, "created_at": r["created_at"].isoformat(), "metrics": summarize_run(items),
            "lang_pairs": lang_pairs(items), "judge_agreement": judge_agreement(items, cfg),
        })
    report["runs"].sort(key=lambda r: r["created_at"], reverse=True)
    if a is None or b is None:
        if {"v1_translate", "v2_multilingual"} <= runs.keys():
            a, b = "v1_translate", "v2_multilingual"
        elif len(runs) >= 2:
            b, a = report["runs"][0]["config"], report["runs"][1]["config"]
    if a in items_by_cfg and b in items_by_cfg:
        report["comparison"] = {"a": a, "b": b, **compare(items_by_cfg[a], items_by_cfg[b])}
    return report


def _f(x, pct=False):
    if x is None:
        return "–"
    return f"{x * 100:.1f}%" if pct else f"{x:.3f}"


def _p(x):
    return "–" if x is None else ("<0.001" if x < 0.001 else f"{x:.3f}")


def write_markdown(report: dict, path: Path = RESULTS_MD) -> str:
    c = report["comparison"]
    runs = {r["config"]: r for r in report["runs"]}
    a, b = runs[c["a"]], runs[c["b"]]
    lines = [f"# Eval results: {c['a']} vs {c['b']}", "",
             f"Paired over {c['n_common']} questions. 95% CIs from 1,000 bootstrap resamples.", "",
             f"| Metric | {c['a']} | {c['b']} | Δ (B − A) [95% CI] | p |", "|---|---|---|---|---|"]
    for key, (label, *_rest) in METRICS.items():
        ma, mb, d = a["metrics"][key], b["metrics"][key], c[key]
        is_lat = key == "latency_ms"
        fmt = (lambda x: "–" if x is None else f"{x:.0f}") if is_lat else _f
        lines.append(f"| {label} | {fmt(ma['mean'])} [{fmt(ma['lo'])}, {fmt(ma['hi'])}] "
                     f"| {fmt(mb['mean'])} [{fmt(mb['lo'])}, {fmt(mb['hi'])}] "
                     f"| {fmt(d['diff'])} [{fmt(d['lo'])}, {fmt(d['hi'])}] | {_p(d['p_value'])} |")
    lines += ["", "## By language pair (answer accuracy)", "",
              f"| Question → Video | n | {c['a']} | {c['b']} |", "|---|---|---|---|"]
    pa = {(r["question_lang"], r["video_lang"]): r for r in a["lang_pairs"]}
    pb = {(r["question_lang"], r["video_lang"]): r for r in b["lang_pairs"]}
    for pair in sorted(pa.keys() | pb.keys()):
        ra, rb = pa.get(pair, {}), pb.get(pair, {})
        lines.append(f"| {pair[0]} → {pair[1]} | {rb.get('n') or ra.get('n')} "
                     f"| {_f(ra.get('answer_accuracy'), True)} | {_f(rb.get('answer_accuracy'), True)} |")
    for r in (a, b):
        ja = r["judge_agreement"]
        if ja:
            lines += ["", f"Judge agreement ({r['config']}): {ja['agreement'] * 100:.0f}% over {ja['n']} "
                      f"human-labeled answers, Cohen's κ = {_f(ja['kappa'])}."]
    md = "\n".join(lines) + "\n"
    path.write_text(md)
    return md


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    args = p.parse_args()
    rep = latest_report(args.a, args.b)
    if not rep["comparison"]:
        raise SystemExit(f"Need an eval run for both {args.a} and {args.b}. Run `make eval CONFIG=...` first.")
    print(write_markdown(rep))
    print(f"Wrote {RESULTS_MD}")
