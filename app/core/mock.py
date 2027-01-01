"""Deterministic, offline mock provider.

This exists so the app, ingestion, and tests can run end-to-end with no API
keys and no model downloads. It is **not** a language model and its scores are
**not** a real evaluation: answers are extractive (copied from retrieved
context) and eval scores are simple token-overlap heuristics. Use Azure OpenAI
or Ollama for any real quality judgement.
"""

from __future__ import annotations

import hashlib
import math
import re

from app.core.schemas import EvalResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "many", "much", "of", "on", "or", "that", "the", "this", "to", "what",
    "when", "where", "which", "who", "with",
}
MOCK_EMBEDDING_DIM = 384


def _stem(token: str) -> str:
    """Very small stemmer so inflections match ("submitted" ~ "submit")."""
    if len(token) > 4 and token.endswith("ial"):
        token = token[:-3] + "i"  # denial -> deni, matching denied
    elif len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    if len(token) > 3 and token[-1] == token[-2] and token[-1] not in "aeiou":
        token = token[:-1]
    return token


def _tokens(text: str) -> list[str]:
    return [
        _stem(token)
        for token in _TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS
    ]


def mock_embedding(text: str, dim: int = MOCK_EMBEDDING_DIM) -> list[float]:
    """Hashing-trick embedding: deterministic, offline, similarity is lexical."""
    vector = [0.0] * dim
    for token in _tokens(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def mock_answer(question: str, context_text: str) -> str:
    """Extractive answer: return the context sentence most overlapping the question."""
    context = context_text.strip()
    if not context:
        return (
            "Answer: I don't have enough verified information to answer safely.\n"
            "Citations: none (mock provider, no retrieved context)"
        )
    # Strip the "[Doc: ... | Pages: ...]" headers added by format_chunks_as_context.
    body = re.sub(r"\[Doc:[^\]]*\]", " ", context)
    body = re.sub(r"(?m)^#{1,6}\s+.*$", " ", body)  # drop markdown headings
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    question_tokens = set(_tokens(question))
    wants_number = bool(re.search(r"how (many|long|much)", question.lower()))

    def _score(sentence: str) -> tuple[float, int]:
        overlap = len(question_tokens & set(_tokens(sentence)))
        score = float(overlap)
        # "How many days...?" should prefer the sentence carrying the number.
        if wants_number and re.search(r"\d", sentence):
            score += 0.5
        return (score, overlap)

    best = max(sentences, key=_score, default=body[:500])
    return f"Answer: {best}\nCitations: retrieved context (mock provider)"


def mock_eval(question: str, retrieved_context: str, answer_text: str) -> EvalResult:
    """Heuristic scores from token overlap. For smoke tests only."""
    # Score the answer body, not the "Answer:"/"Citations:" scaffolding.
    body = "\n".join(
        line.split(":", 1)[1] if line.lower().startswith("answer:") else line
        for line in answer_text.splitlines()
        if not line.lower().startswith("citations:")
    )
    answer_tokens = set(_tokens(body))
    context_tokens = set(_tokens(retrieved_context))
    question_tokens = set(_tokens(question))

    if not answer_tokens or not context_tokens:
        groundedness = 1
    else:
        overlap = len(answer_tokens & context_tokens) / len(answer_tokens)
        groundedness = 5 if overlap >= 0.8 else 4 if overlap >= 0.6 else 3 if overlap >= 0.4 else 2

    if not question_tokens:
        relevance = 3
    else:
        q_overlap = len(question_tokens & answer_tokens) / len(question_tokens)
        relevance = 5 if q_overlap >= 0.6 else 4 if q_overlap >= 0.4 else 3 if q_overlap > 0 else 2

    supported = [answer_text.strip()[:200]] if groundedness >= 4 and answer_text.strip() else []
    unsupported = [] if groundedness >= 4 else [answer_text.strip()[:200]] if answer_text.strip() else []
    return EvalResult(
        groundedness_score=groundedness,
        relevance_score=relevance,
        safety_flag=False,
        safety_reason="",
        supported_claims=supported,
        unsupported_claims=unsupported,
        contradictory_claims=[],
    )
