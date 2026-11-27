"""Write ask() results to the requests table."""

from datetime import datetime

from tubeqa.db import execute


def log_request(row: dict, created_at: datetime | None = None, is_simulated: bool = False) -> None:
    execute(
        """INSERT INTO requests (request_id, created_at, video_id, question, question_lang, video_lang,
               config_version, top_score, n_chunks, retrieve_ms, llm_ms, total_ms, tokens_in, tokens_out,
               cost_usd, refused, answer, cited_chunks, is_simulated, project_id, scope)
           VALUES (CAST(:request_id AS uuid), COALESCE(CAST(:created_at AS timestamptz), now()), :video_id, :question, :question_lang, :video_lang,
               :config_version, :top_score, :n_chunks, :retrieve_ms, :llm_ms, :total_ms, :tokens_in, :tokens_out,
               :cost_usd, :refused, :answer, :cited_chunks, :is_simulated, :project_id, :scope)""",
        created_at=created_at, is_simulated=is_simulated, **({"project_id": None, "scope": "video"} | row),
    )


def set_feedback(request_id: str, value: int) -> bool:
    return execute("UPDATE requests SET feedback=:f WHERE request_id=CAST(:r AS uuid)", f=value, r=request_id) > 0


def set_judge_score(request_id: str, score: float) -> None:
    execute("UPDATE requests SET judge_score=:s WHERE request_id=CAST(:r AS uuid)", s=score, r=request_id)
