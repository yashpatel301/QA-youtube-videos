"""Prompt templates."""

from tubeqa.config import LANG_NAMES


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def format_context(chunks: list[dict]) -> str:
    """[C1] (03:20–04:20) text; with the video title when excerpts come from several videos."""
    def label(c):
        span = f"{fmt_ts(c['start_s'])}–{fmt_ts(c['end_s'])}"
        return f"{c['title']}, {span}" if c.get("title") else span
    return "\n\n".join(f"[C{i}] ({label(c)})\n{c['text']}" for i, c in enumerate(chunks, 1))


ANSWER_SYSTEM = """You answer questions about YouTube videos using ONLY the transcript excerpts provided.
Each excerpt is labeled like [C1] with its time range (and the video title when there are several videos).

Rules:
- Use only information in the excerpts. Do not use outside knowledge.
- If the excerpts do not contain the answer, set "not_found" to true and leave "answer" empty.
- Write the answer in {lang_name}, regardless of the transcript's language.
- Be concise: 1-4 sentences, unless the question or the project instructions ask for a list.
- For a list, put each item on its own line starting with "- " (separate lines with a newline).
- List every excerpt you used in "citations". Do not write citation labels like [C1] in the answer text.

Respond with JSON only:
{{"answer": "...", "citations": ["C1", "C3"], "not_found": false}}"""


PROJECT_INSTRUCTIONS = """

Project instructions from the user. Follow them for focus, tone and format, but the rules above always win
(use only the excerpts, answer in the language stated above, keep the JSON format):
<project_instructions>
{instructions}
</project_instructions>"""


def answer_messages(question: str, chunks: list[dict], answer_lang: str, instructions: str = "") -> list[dict]:
    system = ANSWER_SYSTEM.format(lang_name=LANG_NAMES.get(answer_lang, answer_lang))
    if instructions.strip():
        system += PROJECT_INSTRUCTIONS.format(instructions=instructions.strip())
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Transcript excerpts:\n\n{format_context(chunks)}\n\nQuestion: {question}"},
    ]


def translate_messages(text: str, target_lang: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": f"Translate the user's text into {LANG_NAMES.get(target_lang, target_lang)}. "
            "Output only the translation, nothing else.",
        },
        {"role": "user", "content": text},
    ]


SUMMARY_SYSTEM = """You write a chapter outline of a YouTube video from its timestamped transcript.
Return 5 to 8 bullets in chronological order. Each bullet is one short sentence describing a section,
with the start time (in seconds) of that section taken from the excerpt labels.
Write the bullets in {lang_name}.

Respond with JSON only:
{{"bullets": [{{"start_s": 0, "text": "..."}}]}}"""


def summary_messages(chunks: list[dict], lang: str) -> list[dict]:
    context = "\n".join(f"[{int(c['start_s'])}s] {c['text']}" for c in chunks)
    return [
        {"role": "system", "content": SUMMARY_SYSTEM.format(lang_name=LANG_NAMES.get(lang, lang))},
        {"role": "user", "content": f"{context[:60000]}\n\nWrite the bullets in {LANG_NAMES.get(lang, lang)}, "
                                    "even if the transcript is in another language."},
    ]


JUDGE_SYSTEM = """You grade answers from a video question-answering system.
Compare the SYSTEM ANSWER to the GOLD ANSWER. The answers may be in different languages; compare meaning.
The system answer is correct if it states the key facts of the gold answer without contradicting it.
Extra correct detail is fine. Vague, partial or wrong answers are incorrect.

Respond with JSON only:
{"correct": true, "reason": "one short sentence"}"""


def judge_messages(question: str, gold: str, answer: str) -> list[dict]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": f"QUESTION: {question}\n\nGOLD ANSWER: {gold}\n\nSYSTEM ANSWER: {answer}"},
    ]


QUESTION_DRAFT_SYSTEM = """You write evaluation questions for a video Q&A system.
Given a transcript excerpt, write ONE specific factual question that is answered in the excerpt,
and a short gold answer (1-2 sentences) in English. Write the question in {lang_name}.

Respond with JSON only:
{{"question": "...", "gold_answer": "..."}}"""


def draft_messages(chunk_text: str, question_lang: str) -> list[dict]:
    return [
        {"role": "system", "content": QUESTION_DRAFT_SYSTEM.format(lang_name=LANG_NAMES.get(question_lang, question_lang))},
        {"role": "user", "content": chunk_text},
    ]


PARAPHRASE_SYSTEM = """Rewrite the user's question in 2 different ways with the same meaning, in the same language.
Respond with JSON only: {"paraphrases": ["...", "..."]}"""


def paraphrase_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": PARAPHRASE_SYSTEM}, {"role": "user", "content": question}]


REFUSAL_TEXT = {
    "en": "This doesn't seem to be covered in the video.",
    "es": "Esto no parece estar cubierto en el video.",
    "hi": "ऐसा लगता है कि इस वीडियो में इसके बारे में नहीं बताया गया है।",
    "fr": "Cela ne semble pas être abordé dans la vidéo.",
    "de": "Das scheint im Video nicht behandelt zu werden.",
    "pt": "Isso não parece ser abordado no vídeo.",
}


def refusal_text(lang: str) -> str:
    return REFUSAL_TEXT.get(lang, REFUSAL_TEXT["en"])


DISCOVER_SYSTEM = """You turn a learner's request into YouTube search queries.
Return 2 short search queries (3 to 7 words each) that would find clear explanatory videos on the topic:
lectures, tutorials and explainers rather than news, music or shorts. Use the project context, if given, to stay on topic.
Write the queries in {lang_name}.

Respond with JSON only:
{{"queries": ["...", "..."]}}"""


def discover_messages(request: str, lang: str, project_name: str = "", instructions: str = "") -> list[dict]:
    ctx = ""
    if project_name or instructions:
        ctx = f"Project: {project_name}\n{instructions}".strip() + "\n\n"
    return [
        {"role": "system", "content": DISCOVER_SYSTEM.format(lang_name=LANG_NAMES.get(lang, lang))},
        {"role": "user", "content": f"{ctx}Request: {request}"},
    ]
