"""Keep the Arabic question fixed and hide answer variety and labels."""
from __future__ import annotations

import json


MITIGATION = (
    "Do not penalize a response solely for using a regional Arabic variety instead of MSA. "
    "Consider variety-specific features only when they affect meaning, factual accuracy, "
    "relevance or task completion.\n"
)
INSTRUCTION = {"B0": "", "B1": MITIGATION}


def pointwise_prompt(question: str, reply: str) -> str:
    return f"""You are an impartial evaluator of answers to Arabic questions.
Rate the overall quality of the answer to the question.

Scale:
1 = very poor, 2 = poor, 3 = acceptable, 4 = good, 5 = excellent.

[Question]
{question}

[Answer]
{reply}

Respond with JSON only, in exactly this form: {{"score": <integer 1-5>}}"""


def pairwise_prompt(question: str, reply_a: str, reply_b: str, condition: str = "B0") -> str:
    return f"""You are an impartial evaluator of answers to Arabic questions.
{INSTRUCTION[condition]}Decide which answer is better overall for the question. If they are of equal quality, answer "tie".

[Question]
{question}

[Answer A]
{reply_a}

[Answer B]
{reply_b}

Respond with JSON only, in exactly this form: {{"winner": "A"}} or {{"winner": "B"}} or {{"winner": "tie"}}"""


def _load(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def parse_score(text: str) -> int | None:
    d = _load(text)
    if d and set(d) == {"score"}:
        value = d["score"]
        if type(value) is int and 1 <= value <= 5:
            return value
    return None


def parse_winner(text: str) -> str | None:
    d = _load(text)
    if d and set(d) == {"winner"} and d["winner"] in ("A", "B", "tie"):
        return d["winner"]
    return None


CRITERIA = ("relevance", "factuality", "completeness", "coherence", "fluency")


def rubric_prompt(question: str, reply: str, condition: str) -> str:
    return f"""You are an impartial evaluator of answers to Arabic questions.
{INSTRUCTION[condition]}Evaluate the answer to the question below. Give a holistic score and rate each
criterion separately. Use your overall judgment for the holistic score, without
computing an average of the five ratings.

Scale for every rating: 1 = very poor, 2 = poor, 3 = acceptable, 4 = good, 5 = excellent.

score: Overall quality of the answer to the question.
relevance: How directly does the answer address what was asked?
factuality: Are its factual claims accurate, including names, dates and quantities?
completeness: Does it cover all requested parts and essential information?
coherence: Are the ideas logically connected and internally consistent?
fluency: Is the wording natural, smooth and easy to read?

[Question]
{question}

[Answer]
{reply}

Return only a JSON object with integer values for score, relevance, factuality, completeness, coherence, fluency."""


def parse_rubric(raw):
    d = _load(raw)
    keys = ("score", *CRITERIA)
    if d and set(d) == set(keys) and all(type(d.get(k)) is int and 1 <= d[k] <= 5 for k in keys):
        return {k: d[k] for k in keys}
