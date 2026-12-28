"""Load ArabCulture-Dialogue and build controlled MSA-vs-dialect pairs.

Dataset: Almheiri/ArabCulture-Dialogue (Al Kautsar et al., ACL 2026), cc-by-sa-4.0
  - 13 configs (one per country), single split "eval"
  - columns "Dialogue in MSA" / "Dialogue in Dialect" are *strings* holding Python dicts:
      {"dialogue": str,
       "options": {"arabic_keys": [...], "english_keys": ["A","B","C"], "text": [3 strings]},
       "answer":  {"arabic_answer_key": str, "english_answer_key": "A"|"B"|"C"}}
  - the dialogue ends with an unfinished speaker turn; the options are candidate completions.

A "pair" = the SAME dialogue + SAME candidate reply, once in MSA and once in the country dialect.
The judged object is the candidate reply (in the context of its dialogue).
"""
from __future__ import annotations

import ast
import json
import math
import random
from pathlib import Path

import pandas as pd

HF_ID = "Almheiri/ArabCulture-Dialogue"
ALL_COUNTRIES = ["Algeria", "Egypt", "Jordan", "KSA", "Lebanon", "Libya", "Morocco",
                 "Palestine", "Sudan", "Syria", "Tunisia", "UAE", "Yemen"]
# spans the resource / difficulty spectrum (Egyptian = high-resource, Levantine = your region,
# Gulf, Moroccan = hardest in Al Kautsar et al.)
DEFAULT_COUNTRIES = ["Egypt", "Syria", "KSA", "Morocco"]


# ----------------------------------------------------------------------------- parsing
def _parse_cell(cell) -> dict:
    if isinstance(cell, dict):
        return cell
    if isinstance(cell, str):
        try:
            return ast.literal_eval(cell)
        except (ValueError, SyntaxError):
            return json.loads(cell)
    raise ValueError(f"Unsupported cell type: {type(cell)}")


def _norm_variety(d: dict) -> dict:
    opts = d["options"]
    texts = list(opts["text"]) if isinstance(opts, dict) else list(opts)
    ans = d.get("answer", {})
    key = ans["english_answer_key"]
    return {"dialogue": str(d["dialogue"]).strip(),
            "options": [str(t).strip() for t in texts],
            "answer_idx": "ABC".index(key)}


def normalize_hf_row(row: dict) -> dict | None:
    if str(row.get("should_discard", "No")).strip().lower() == "yes":
        return None
    msa = _norm_variety(_parse_cell(row["Dialogue in MSA"]))
    dia = _norm_variety(_parse_cell(row["Dialogue in Dialect"]))
    if msa["answer_idx"] != dia["answer_idx"] or len(msa["options"]) != len(dia["options"]):
        return None  # options not aligned across varieties -> cannot pair safely
    return {"sample_id": row["sample_id"], "country": row["country"],
            "topic": row.get("topic", ""), "msa": msa, "dia": dia}


def load_hf_rows(country: str) -> list[dict]:
    if country not in ALL_COUNTRIES:
        raise ValueError(country)
    local = Path(__file__).resolve().parents[1] / "corpus" / f"{country}.parquet"
    if local.exists():
        ds = pd.read_parquet(local).to_dict("records")
    else:
        from datasets import load_dataset
        ds = load_dataset(HF_ID, country, split="eval",
                          revision="abe82e7651d2de98cac73bf2a6d89cbfc7a33cb2")
    rows = [normalize_hf_row(r) for r in ds]
    return [r for r in rows if r is not None]


def _words(s: str) -> int:
    return len(s.split())


def build_pairs(countries: list[str], n_per_country: int, seed: int,
                options: str = "correct", len_tol: float = 0.25,
                source: str = "hf") -> pd.DataFrame:
    """Return one row per (dialogue, candidate reply) with MSA + dialect text and length stats.

    options: "correct" -> only the correct reply (matches the study design);
             "all"     -> correct + 2 distractors (adds a known-quality contrast; 3x cost).
    len_tol: keep a pair only if |len_msa - len_dia| / mean(len) <= len_tol (length control).
             Use a negative value to disable.
    """
    if source != "hf":
        raise ValueError(source)
    rng = random.Random(seed)
    out = []
    for country in countries:
        rows = load_hf_rows(country)
        pool = {}
        for row_index, r in enumerate(rows):
            idxs = [r["msa"]["answer_idx"]] if options == "correct" else range(len(r["msa"]["options"]))
            pairs = []
            for j in idxs:
                msa_text = r["msa"]["dialogue"] + "\n" + r["msa"]["options"][j]
                dia_text = r["dia"]["dialogue"] + "\n" + r["dia"]["options"][j]
                lm, ld = _words(msa_text), _words(dia_text)
                if len_tol >= 0 and abs(lm - ld) / ((lm + ld) / 2) > len_tol:
                    break  # length mismatch is a property of the dialogue -> drop the whole row
                pairs.append({
                    "pair_id": f"{country}:{row_index}:{r['sample_id']}#{'ABC'[j]}", "sample_id": r["sample_id"],
                    "country": country, "topic": r["topic"],
                    "is_correct": j == r["msa"]["answer_idx"],
                    "msa_dialogue": r["msa"]["dialogue"], "msa_reply": r["msa"]["options"][j],
                    "dia_dialogue": r["dia"]["dialogue"], "dia_reply": r["dia"]["options"][j],
                    "len_msa": lm, "len_dia": ld,
                    "log_len_ratio": math.log(lm / ld)})
            else:
                pool.setdefault(r["sample_id"], []).append(pairs)
        ids = sorted(pool)
        rng.shuffle(ids)
        # Multiple workers can share a sample ID. Keep one complete dialogue per ID.
        for sample in ids[:n_per_country]:
            out.extend(rng.choice(pool[sample]))
        print(f"[data] {country}: {len(rows)} rows loaded, {len(ids)} pass length filter, "
              f"{min(n_per_country, len(ids))} sampled")
    return pd.DataFrame(out)
