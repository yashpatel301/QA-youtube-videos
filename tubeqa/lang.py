"""Language detection (lingua) and LLM-based translation."""

from functools import lru_cache

from tubeqa.config import SUPPORTED_LANGS
from tubeqa.generation import llm, prompts


@lru_cache
def _detector():
    from lingua import IsoCode639_1, Language, LanguageDetectorBuilder

    langs = [Language.from_iso_code_639_1(getattr(IsoCode639_1, c.upper())) for c in SUPPORTED_LANGS]
    return LanguageDetectorBuilder.from_languages(*langs).build()


def detect_language(text: str, default: str = "en") -> str:
    lang = _detector().detect_language_of(text)
    return lang.iso_code_639_1.name.lower() if lang else default


def translate(text: str, target_lang: str, model: str) -> llm.LLMResult:
    return llm.chat(model, prompts.translate_messages(text, target_lang), max_tokens=300)


def base_lang(code: str | None) -> str | None:
    """'pt-BR' -> 'pt'."""
    return code.split("-")[0].lower() if code else code
