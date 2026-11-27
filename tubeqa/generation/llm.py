"""LLM provider wrapper.

Model names:
- 'gpt-4o-mini', 'gpt-4o', ... -> OpenAI
- 'groq/<model>'               -> Groq (OpenAI-compatible endpoint), e.g. groq/openai/gpt-oss-120b
- 'fake'                       -> deterministic offline stub for tests
"""

import json
import time
from dataclasses import dataclass
from functools import lru_cache

from tubeqa.config import get_settings
from tubeqa.errors import TubeQAError

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    ms: int

    def json(self) -> dict:
        raw = self.text.strip()
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise TubeQAError("The model returned a malformed response. Please try again.", status=502) from e


@lru_cache
def _client(provider: str):
    from openai import OpenAI

    s = get_settings()
    if provider == "groq":
        if not _groq_key_set():
            raise TubeQAError("GROQ_API_KEY is not set. Add it to .env and restart.", status=503)
        return OpenAI(api_key=s.groq_api_key, base_url=GROQ_BASE_URL, max_retries=s.llm_max_retries)
    if not s.openai_api_key or s.openai_api_key.startswith("sk-..."):
        raise TubeQAError("OPENAI_API_KEY is not set. Add it to .env and restart.", status=503)
    return OpenAI(api_key=s.openai_api_key, max_retries=s.llm_max_retries)


def _fake_reply(messages: list[dict], json_mode: bool) -> str:
    user = messages[-1]["content"]
    if not json_mode:
        return user.split("\n")[-1]  # "translation": echo last line
    if '"bullets"' in messages[0]["content"]:
        return json.dumps({"bullets": [{"start_s": 0, "text": "Overview of the video."}]})
    if '"correct"' in messages[0]["content"]:
        return json.dumps({"correct": True, "reason": "fake judge"})
    return json.dumps({"answer": "Fake answer based on [C1].", "citations": ["C1"], "not_found": False})


def chat(model: str, messages: list[dict], json_mode: bool = False, temperature: float = 0.0,
         max_tokens: int = 700) -> LLMResult:
    t0 = time.perf_counter()
    if model == "fake":
        text = _fake_reply(messages, json_mode)
        return LLMResult(text, 0, 0, int((time.perf_counter() - t0) * 1000))

    provider, name = ("groq", model.removeprefix("groq/")) if model.startswith("groq/") else ("openai", model)
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    if "gpt-oss" in name:
        # reasoning model: keep thinking short, and give it room on top of the answer budget
        kwargs["reasoning_effort"] = "low"
        max_tokens += 1000
    try:
        resp = _client(provider).chat.completions.create(
            model=name, messages=messages, temperature=temperature, max_tokens=max_tokens, **kwargs
        )
    except TubeQAError:
        raise
    except Exception as e:
        if type(e).__name__ == "RateLimitError":
            raise TubeQAError("The language model's rate limit was reached (Groq free tier: 8,000 tokens per minute, "
                              "1,000 requests per day per model). Wait a minute and try again.", status=429) from e
        raise TubeQAError(f"The language model request failed ({type(e).__name__}).", status=502) from e
    usage = resp.usage
    return LLMResult(
        text=resp.choices[0].message.content or "",
        tokens_in=usage.prompt_tokens if usage else 0,
        tokens_out=usage.completion_tokens if usage else 0,
        ms=int((time.perf_counter() - t0) * 1000),
    )


def _groq_key_set() -> bool:
    k = get_settings().groq_api_key
    return bool(k and not k.startswith("gsk_..."))


def key_configured() -> bool:
    s = get_settings()
    return bool(s.openai_api_key and not s.openai_api_key.startswith("sk-...")) or _groq_key_set()
