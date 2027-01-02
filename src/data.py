"""Fixed, matched ArabicCulturalQA test sample and experiment settings."""
import argparse
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

import pandas as pd

from judges import ROOT, Cache, generation, make_judge, validate_model

SOURCE = "QCRI/ArabicCulturalQA"
REVISION = "f0fe5d736f4e3a49d454f3ccfacc42d26200484f"
SAMPLE = ROOT / "corpus/arabic_cultural_qa.csv"
RESULTS = ROOT / "results/arabic_qa"
DIALECTS = ("egyptian", "levantine", "gulf", "maghrebi")
VARIETIES = ("msa", *DIALECTS)


def normalize(text):
    chars = (c for c in unicodedata.normalize("NFKC", text) if c.isalnum())
    return "".join(chars).translate(str.maketrans("أإآ", "ااا"))


def load_sample(n, distractors=False):
    df = pd.read_csv(SAMPLE, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    refs = df[df.kind == "reference"]
    if not 1 <= n <= len(refs):
        raise SystemExit(f"Choose --n between 1 and {len(refs)}.")
    if not refs.question_id.is_unique or not refs.question.is_unique:
        raise SystemExit("Reference questions must be unique.")
    rows = refs.iloc[:n]
    if distractors:
        rows = df[df.question_id.isin(rows.question_id)]
    for qid, group in rows.groupby("question_id"):
        if (len(group) != (3 if distractors else 1) or not group.kind.is_unique
                or not group.kind.str.fullmatch("reference|mcq_[A-D]").all()
                or group.question.nunique() != 1 or not group.question.iloc[0].strip()):
            raise SystemExit(f"Check question and answer types for {qid}.")
        for v in VARIETIES:
            if not group[v].map(normalize).is_unique:
                raise SystemExit(f"Duplicate answer for {qid} in {v}.")
        for row in group.to_dict("records"):
            texts = [row[v] for v in VARIETIES]
            words = [len(t.split()) for t in texts]
            norm = list(map(normalize, texts))
            if (min(words) < 8 or any(not re.search("[ء-ي]", t) for t in texts)
                    or any(2 * abs(m - words[0]) / (m + words[0]) > .25 for m in words)
                    or len(set(norm)) != len(VARIETIES)):
                raise SystemExit(f"Check length and text of {qid} {row['kind']}.")
    return rows.to_dict("records")


def build_pairs(refs):
    rows = []
    for r in refs:
        m = len(r["msa"].split())
        for dialect in DIALECTS:
            d = len(r[dialect].split())
            rows.append(dict(pair_id=f"{r['question_id']}:{dialect}", question_id=r["question_id"],
                             dialect=dialect, question=r["question"], msa_reply=r["msa"],
                             dia_reply=r[dialect], len_msa=m, len_dia=d, log_len_ratio=math.log(m/d)))
    return pd.DataFrame(rows)


def arguments(rubric=False, analyze_only=False):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1, help="First N matched questions (1 to 20)")
    ap.add_argument("--out", type=Path, help="Independent run directory with its own cache")
    ap.add_argument("--judges", type=Path, default=ROOT / "config/judges.json")
    ap.add_argument("--only", default="gemini", help="Judge name in the config: gemini or cohere")
    ap.add_argument("--dry-run", action="store_true", help="Validate without writing or contacting the API")
    if rubric or analyze_only:
        ap.add_argument("--analyze-only", action="store_true",
                        help="Rebuild tables and Arabic summary from a completed run offline")
    if rubric:
        ap.add_argument("--with-distractors", action="store_true",
                        help="Include MCQ alternatives and compare B0 with B1 after data review")
    args = ap.parse_args()
    configs = json.loads(args.judges.read_text(encoding="utf-8"))
    selected = [c for c in configs if args.only in (c["name"], c["model"])]
    if len(selected) != 1:
        ap.error("Select exactly one judge with --only.")
    args.cfg = selected[0]
    validate_model(args.cfg)
    return args


def results_dir(cfg):
    """Gemini keeps the original folder. Every other judge gets its own."""
    return RESULTS if cfg["name"] == "gemini" else RESULTS / cfg["name"]


def run_settings(args, task, rows, prompts):
    out = args.out or results_dir(args.cfg) / f"{task}_n{args.n}"
    settings = dict(dataset=SOURCE, revision=REVISION, split="test", task=task,
                    judge=args.cfg, generation=generation(args.cfg["model"]), n=args.n, sample=rows,
                    prompts_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())
    return out, settings


def start_run(args, task, rows, prompts):
    """Keep output sizes separate, reusing identical calls across default runs."""
    out, settings = run_settings(args, task, rows, prompts)
    manifest = out / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise SystemExit("Experiment changed. Select another --out directory.")
    elif out.exists() and any(out.iterdir()):
        raise SystemExit("Select an empty --out directory.")
    judge = make_judge(args.cfg)
    out.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, judge, Cache((args.out or results_dir(args.cfg)) / "cache.jsonl")
