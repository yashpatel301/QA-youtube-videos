"""LLM-as-judge: is the system answer correct w.r.t. the gold answer?"""

from tubeqa.config import get_settings
from tubeqa.generation import llm, prompts


def judge(question: str, gold_answer: str, answer: str, model: str | None = None) -> tuple[bool, str]:
    model = model or get_settings().judge_model
    res = llm.chat(model, prompts.judge_messages(question, gold_answer, answer), json_mode=True, max_tokens=150)
    out = res.json()
    return bool(out.get("correct")), str(out.get("reason", ""))


def score_answer(q: dict, answer: str, refused: bool, model: str | None = None) -> tuple[bool, str]:
    """Correctness for one eval question, handling refusals without calling the LLM."""
    if not q["answerable"]:
        return refused, "correctly refused" if refused else "answered an unanswerable question"
    if refused:
        return False, "refused an answerable question"
    return judge(q["question"], q["gold_answer"], answer, model)
