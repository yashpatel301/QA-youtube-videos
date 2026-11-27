"""Embedding provider wrapper.

- 'BAAI/bge-m3' (default) via sentence-transformers, runs locally on CPU, free
- OpenAI models: 'text-embedding-3-small', 'text-embedding-3-large'
- 'fake': deterministic hashed bag-of-words, for offline tests
"""

import hashlib
import math
import re
from functools import lru_cache

from tubeqa.config import get_settings
from tubeqa.errors import TubeQAError

FAKE_DIM = 4096


def _fake_embed(text: str) -> list[float]:
    vec = [0.0] * FAKE_DIM
    for tok in re.findall(r"\w+", text.lower()):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % FAKE_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@lru_cache
def _openai_client():
    from openai import OpenAI

    key = get_settings().openai_api_key
    if not key or key.startswith("sk-..."):
        raise TubeQAError("OPENAI_API_KEY is not set. Add it to .env and restart.", status=503)
    return OpenAI(api_key=key)


@lru_cache
def _st_model(name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise TubeQAError("sentence-transformers is not installed (needed for bge-m3).", status=503) from e
    return SentenceTransformer(name)


def embed_texts(texts: list[str], model: str) -> tuple[list[list[float]], int]:
    """Returns (vectors, input_tokens)."""
    if not texts:
        return [], 0
    if model == "fake":
        return [_fake_embed(t) for t in texts], 0
    if model.startswith("BAAI/"):
        vecs = _st_model(model).encode(texts, normalize_embeddings=True, batch_size=16)
        return [v.tolist() for v in vecs], 0

    client = _openai_client()
    vectors, tokens = [], 0
    for i in range(0, len(texts), 100):
        try:
            resp = client.embeddings.create(model=model, input=texts[i : i + 100])
        except Exception as e:
            raise TubeQAError(f"Embedding request failed: {type(e).__name__}", status=502) from e
        vectors.extend(d.embedding for d in resp.data)
        tokens += resp.usage.prompt_tokens
    return vectors, tokens


def embed_query(text: str, model: str) -> tuple[list[float], int]:
    vecs, tokens = embed_texts([text], model)
    return vecs[0], tokens
