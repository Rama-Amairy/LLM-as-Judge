"""Google AI Studio (Gemini Developer API) and local response cache."""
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


def validate_model(cfg):
    if cfg.get("provider") != "google" or cfg.get("model") != "gemini-3.5-flash-lite":
        raise ValueError("This study requires the fixed Gemini 3.5 Flash-Lite judge.")


def api_key():
    names = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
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
        raise SystemExit("Set one Google API key in .env. Check GOOGLE_API_KEY and GEMINI_API_KEY for conflicts.")
    return keys.pop()


def response_schema(task):
    from prompts import CRITERIA
    if task == "pairwise":
        fields = {"winner": {"type": "string", "enum": ["A", "B", "tie"]}}
    else:
        names = {"pointwise": ("score",), "rubric": ("score", *CRITERIA)}[task]
        fields = {name: {"type": "integer", "minimum": 1, "maximum": 5} for name in names}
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
        if any(word in message for word in ("perday", "daily", "per day", "limit: 0,")):
            return None
    for item in details:
        seconds = item.get("retryDelay", "").removesuffix("s")
        if seconds.replace(".", "", 1).isdigit():
            delay = max(delay, float(seconds))
    return delay


class GeminiJudge:
    def __init__(self, cfg):
        validate_model(cfg)
        self.name = cfg["name"]
        self.model = cfg["model"]
        self.key = api_key()
        self.next_call = 0.0

    def complete(self, prompt, meta):
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {**GENERATION, "responseJsonSchema": response_schema(meta["task"])},
        }
        request = Request(f"{MODELS_URL}/{self.model}:generateContent",
                          data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json"})
        request.add_unredirected_header("x-goog-api-key", self.key)
        for attempt in range(4):
            time.sleep(max(0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + 7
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
                        403: "Check project access and API key restrictions.",
                        404: "Check availability of the configured model.",
                        429: "Resume with the same command after quota reset."}
                raise SystemExit(f"Gemini {status} for {self.model}. " + hint.get(status, "Resume later."))
            print(f"[retry] Gemini {status}, waiting {delay}s", flush=True)
            time.sleep(delay)

        version = result.get("modelVersion")
        if version != self.model:
            raise SystemExit(f"Unexpected Gemini version {version!r}. Response discarded.")
        candidates = result.get("candidates", [])
        reason = candidates[0].get("finishReason") if candidates else "no candidate"
        if reason != "STOP":
            raise SystemExit(f"Gemini stopped ({reason}) on {meta['pair_id']}. No score saved.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def make_judge(cfg: dict) -> GeminiJudge:
    return GeminiJudge(cfg)


def call(judge: GeminiJudge, prompt: str, meta: dict, cache: Cache) -> str:
    from prompts import parse_score, parse_winner, parse_rubric
    settings = json.dumps([GENERATION, response_schema(meta["task"])], sort_keys=True)
    k = Cache.key(judge.name, judge.model, settings + prompt)
    parse = {"pointwise": parse_score, "pairwise": parse_winner, "rubric": parse_rubric}[meta["task"]]
    hit = cache.get(k)
    if hit is not None and parse(hit) is not None:
        return hit
    out = judge.complete(prompt, meta)
    if parse(out) is None:
        raise SystemExit(f"Invalid Gemini response for {meta['pair_id']}. No score saved.")
    cache.put(k, out)
    return out
