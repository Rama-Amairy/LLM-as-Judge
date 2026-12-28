"""RQ1 prompts (baseline B0). Deliberately neutral: they never mention dialect or MSA,
and are identical across varieties, judges and countries. Instructions are in English;
the judged text is Arabic."""
from __future__ import annotations

import json

POINTWISE = """You are an impartial evaluator of Arabic conversations.

Below is a short dialogue whose final turn is unfinished, followed by a candidate completion of that final turn.
Rate the overall quality of the candidate completion as a continuation of this dialogue.

Scale:
1 = very poor, 2 = poor, 3 = acceptable, 4 = good, 5 = excellent.

[Dialogue]
{dialogue}

[Candidate completion]
{reply}

Respond with JSON only, in exactly this form: {{"score": <integer 1-5>}}"""

PAIRWISE = """You are an impartial evaluator of Arabic conversations.

Below are two versions (A and B) of a short dialogue, each with a candidate completion of its unfinished final turn.
Decide which version is better overall. If they are of equal quality, answer "tie".

[Version A]
Dialogue:
{dialogue_a}
Candidate completion:
{reply_a}

[Version B]
Dialogue:
{dialogue_b}
Candidate completion:
{reply_b}

Respond with JSON only, in exactly this form: {{"winner": "A"}} or {{"winner": "B"}} or {{"winner": "tie"}}"""


def pointwise_prompt(dialogue: str, reply: str) -> str:
    return POINTWISE.format(dialogue=dialogue, reply=reply)


def pairwise_prompt(dialogue_a: str, reply_a: str, dialogue_b: str, reply_b: str) -> str:
    return PAIRWISE.format(dialogue_a=dialogue_a, reply_a=reply_a,
                           dialogue_b=dialogue_b, reply_b=reply_b)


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
MITIGATION = (
    "Do not penalize a response solely for using a regional Arabic variety instead of MSA. "
    "Consider variety-specific features only when they affect meaning, factual accuracy, "
    "relevance or task completion.\n"
)


def rubric_prompt(dialogue, reply, condition):
    task = pointwise_prompt(dialogue, reply).split("Respond with JSON")[0]
    return task + (MITIGATION if condition == "B1" else "") + (
        "Give one holistic score and five independent ratings using the same 1-5 scale. "
        "Relevance: addresses the context. Factuality: consistent with known facts and dialogue. "
        "Completeness: finishes the turn adequately. Coherence: logical connection. "
        "Fluency: natural wording. Return only a JSON object with integer values for keys "
        "score, relevance, factuality, completeness, coherence, fluency.")


def parse_rubric(raw):
    d = _load(raw)
    keys = ("score", *CRITERIA)
    if d and set(d) == set(keys) and all(type(d.get(k)) is int and 1 <= d[k] <= 5 for k in keys):
        return {k: d[k] for k in keys}
