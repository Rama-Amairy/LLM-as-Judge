"""Gemini and Cohere judges behind one interface, with a local response cache."""
from __future__ import annotations

import hashlib
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import time
from pathlib import Path


class Cache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.data[rec["k"]] = rec["v"]

    @staticmethod
    def key(judge_name: str, model: str, prompt: str) -> str:
        return hashlib.sha256(f"{judge_name}|{model}|{prompt}".encode()).hexdigest()

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")
        self.data[k] = v


ROOT = Path(__file__).resolve().parents[1]
GENERATION = {"temperature": 0, "maxOutputTokens": 4000, "responseMimeType": "application/json"}
MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
COHERE_URL = "https://api.cohere.com/v2/chat"
COHERE_GENERATION = {"temperature": 0, "max_tokens": 4000}
# The study's fixed judges. Pinned names keep saved runs comparable.
PROVIDERS = {"gemini-3.5-flash-lite": "google", "command-a-03-2025": "cohere"}
KEY_NAMES = {"google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"), "cohere": ("COHERE_API_KEY",)}


def generation(model):
    return COHERE_GENERATION if PROVIDERS[model] == "cohere" else GENERATION


def validate_model(cfg):
    if cfg.get("provider") is None or PROVIDERS.get(cfg.get("model")) != cfg["provider"]:
        raise ValueError(f"Unknown judge. Choose one of {', '.join(PROVIDERS)}.")


def api_key(provider):
    names = KEY_NAMES[provider]
    values = {}
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            name = name.strip().removeprefix("export ")
            if name in names:
                values[name] = value.split("#", 1)[0].strip().strip("\"'")
    keys = {os.getenv(n, "").strip() for n in names} | set(values.values())
    keys.discard("")
    if len(keys) != 1:
        raise SystemExit(f"Set one {provider} API key in .env. Check {' and '.join(names)}.")
    return keys.pop()


def response_schema(task, model="gemini-3.5-flash-lite"):
    from prompts import CRITERIA
    if task == "pairwise":
        fields = {"winner": {"type": "string", "enum": ["A", "B", "tie"]}}
    else:
        names = {"pointwise": ("score",), "rubric": ("score", *CRITERIA)}[task]
        # Cohere rejects numeric ranges in schemas, so list the same five values.
        rating = ({"type": "integer", "enum": [1, 2, 3, 4, 5]} if PROVIDERS[model] == "cohere"
                  else {"type": "integer", "minimum": 1, "maximum": 5})
        fields = {name: dict(rating) for name in names}
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def retry_delay(error, attempt):
    if error.code not in (408, 429, 500, 502, 503, 504):
        return None
    delay = 10 * 2**attempt
    header = error.headers.get("Retry-After", "")
    if header.isdigit():
        delay = max(delay, int(header))
    try:
        body = json.load(error).get("error", {})
    except ValueError:
        return delay
    details = body.get("details", [])
    if error.code == 429:
        message = json.dumps(body).lower()
        if any(word in message for word in ("perday", "daily", "per day", "limit: 0,",
                                            "per month", "/ month")):
            return None
    for item in details:
        seconds = item.get("retryDelay", "").removesuffix("s")
        if seconds.replace(".", "", 1).isdigit():
            delay = max(delay, float(seconds))
    return delay


class Judge:
    """Shared pacing and retries. Subclasses build the request and read the reply."""
    label, spacing = "", 0.0

    def __init__(self, cfg):
        validate_model(cfg)
        self.name = cfg["name"]
        self.model = cfg["model"]
        self.key = api_key(cfg["provider"])
        self.next_call = 0.0

    def post(self, url, payload, header, value):
        request = Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json"})
        request.add_unredirected_header(header, value)
        return request

    def complete(self, prompt, meta):
        request = self.request(prompt, meta["task"])
        for attempt in range(4):
            time.sleep(max(0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + self.spacing
            try:
                with urlopen(request, timeout=120) as response:
                    result = json.load(response)
                break
            except HTTPError as exc:
                status = exc.code
                delay = retry_delay(exc, attempt)
            except (URLError, TimeoutError, ConnectionError):
                status, delay = "connection error", 10 * 2**attempt
            if delay is None or delay > 120 or attempt == 3:
                hint = {400: "Check the request settings and API key.",
                        401: "Check the API key in .env.",
                        403: "Check project access and API key restrictions.",
                        404: "Check availability of the configured model.",
                        429: "Resume with the same command after quota reset."}
                raise SystemExit(f"{self.label} {status} for {self.model}. " + hint.get(status, "Resume later."))
            print(f"[retry] {self.label} {status}, waiting {delay}s", flush=True)
            time.sleep(delay)
        return self.read(result, meta)


class GeminiJudge(Judge):
    label, spacing = "Gemini", 7

    def request(self, prompt, task):
        return self.post(f"{MODELS_URL}/{self.model}:generateContent", {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {**GENERATION, "responseJsonSchema": response_schema(task, self.model)},
        }, "x-goog-api-key", self.key)

    def read(self, result, meta):
        version = result.get("modelVersion")
        if version != self.model:
            raise SystemExit(f"Unexpected Gemini version {version!r}. Response discarded.")
        candidates = result.get("candidates", [])
        reason = candidates[0].get("finishReason") if candidates else "no candidate"
        if reason != "STOP":
            raise SystemExit(f"Gemini stopped ({reason}) on {meta['pair_id']}. No score saved.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


class CohereJudge(Judge):
    label, spacing = "Cohere", 3.5  # Trial keys allow 20 requests a minute.

    def request(self, prompt, task):
        return self.post(COHERE_URL, {
            "model": self.model, "messages": [{"role": "user", "content": prompt}],
            **COHERE_GENERATION,
            "response_format": {"type": "json_object", "json_schema": response_schema(task, self.model)},
        }, "Authorization", f"Bearer {self.key}")

    def read(self, result, meta):
        reason = result.get("finish_reason")
        if reason != "COMPLETE":
            raise SystemExit(f"Cohere stopped ({reason}) on {meta['pair_id']}. No score saved.")
        parts = result.get("message", {}).get("content") or []
        return "".join(p.get("text", "") for p in parts if p.get("type") == "text")


def make_judge(cfg: dict) -> Judge:
    validate_model(cfg)
    return {"google": GeminiJudge, "cohere": CohereJudge}[cfg["provider"]](cfg)


def request_key(name: str, model: str, task: str, prompt: str) -> str:
    settings = json.dumps([generation(model), response_schema(task, model)], sort_keys=True)
    return Cache.key(name, model, settings + prompt)


def call(judge: Judge, prompt: str, meta: dict, cache: Cache) -> str:
    from prompts import parse_score, parse_winner, parse_rubric
    k = request_key(judge.name, judge.model, meta["task"], prompt)
    parse = {"pointwise": parse_score, "pairwise": parse_winner, "rubric": parse_rubric}[meta["task"]]
    hit = cache.get(k)
    if hit is not None and parse(hit) is not None:
        return hit
    out = judge.complete(prompt, meta)
    if parse(out) is None:
        raise SystemExit(f"Invalid {judge.label} response for {meta['pair_id']}. No score saved.")
    cache.put(k, out)
    return out
