"""Run RQ1 on ArabCulture-Dialogue with one fixed Gemini judge."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import prompts
from data import DEFAULT_COUNTRIES, build_pairs
from judges import Cache, call, make_judge, ROOT, GENERATION, validate_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default=ROOT / "config/judges.json")
    ap.add_argument("--only", default="gemini", help="one configured Gemini judge")
    ap.add_argument("--countries", default=",".join(DEFAULT_COUNTRIES))
    ap.add_argument("--n", type=int, default=2, help="dialogues sampled per country")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--options", choices=["correct", "all"], default="correct")
    ap.add_argument("--len-tol", type=float, default=0.25, help="length control; <0 disables")
    ap.add_argument("--source", choices=["hf"], default="hf")
    ap.add_argument("--workers", type=int, choices=[1], default=1)
    ap.add_argument("--out", default="results/gemini_rq1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfgs = json.loads(Path(a.judges).read_text())
    if a.only:
        cfgs = [c for c in cfgs if a.only in (c["name"], c["model"])]

    if len(cfgs) != 1:
        ap.error("Select exactly one judge with --only")
    validate_model(cfgs[0])
    if a.n < 1:
        ap.error("--n must be positive")
    if not a.dry_run:
        judge = make_judge(cfgs[0])
    pairs = build_pairs(a.countries.split(","), a.n, a.seed, a.options, a.len_tol, a.source)
    if pairs.empty or pairs.pair_id.duplicated().any():
        ap.error("Missing or duplicate pairs. Check input data.")
    manifest = out / "run.json"
    settings = json.dumps([cfgs, a.countries, a.n, a.options, a.seed, a.len_tol, GENERATION])
    if (manifest.exists() and manifest.read_text() != settings) or (
            (out / "pairs.csv").exists() and (not manifest.exists() or
             (out / "pairs.csv").read_text() != pairs.to_csv(index=False))):
        ap.error("Different experiment in this folder. Choose a new --out.")
    manifest.write_text(settings)
    pairs.to_csv(out / "pairs.csv", index=False)
    n = len(pairs)
    print(f"[plan] {n} pairs -> per judge: {2 * n} pointwise + {2 * n} pairwise = {4 * n} calls; "
          f"{len(cfgs)} judge(s) -> {4 * n * len(cfgs)} calls total")
    if a.dry_run:
        return

    cache = Cache(out / "cache.jsonl")
    pw_rows, pr_rows = [], []
    recs = pairs.to_dict("records")

    print(f"[run] judge={judge.name} model={judge.model}")

    def point(args):
        r, variety = args
        d, rep = ((r["msa_dialogue"], r["msa_reply"]) if variety == "MSA"
                  else (r["dia_dialogue"], r["dia_reply"]))
        raw = call(judge, prompts.pointwise_prompt(d, rep),
                   {"task": "pointwise", "variety": variety, "pair_id": r["pair_id"],
                    "country": r["country"]}, cache)
        return {"judge": judge.name, "pair_id": r["pair_id"], "country": r["country"],
                "variety": variety, "score": prompts.parse_score(raw), "raw": raw[:200]}

    def pair(args):
        r, first = args  # which variety is in slot A
        m = (r["msa_dialogue"], r["msa_reply"])
        d = (r["dia_dialogue"], r["dia_reply"])
        (da, ra), (db, rb) = (m, d) if first == "MSA" else (d, m)
        slot = {"A": first, "B": "DIALECT" if first == "MSA" else "MSA"}
        raw = call(judge, prompts.pairwise_prompt(da, ra, db, rb),
                   {"task": "pairwise", "slot_variety": slot, "pair_id": r["pair_id"],
                    "country": r["country"]}, cache)
        w = prompts.parse_winner(raw)
        return {"judge": judge.name, "pair_id": r["pair_id"], "country": r["country"],
                "first_slot": first, "winner_slot": w,
                "winner_variety": None if w is None else ("TIE" if w == "tie" else slot[w]),
                "raw": raw[:200]}

    for i, r in enumerate(recs, 1):
        for v in ("MSA", "DIALECT"):
            pw_rows.append(point((r, v)))
        for first in ("MSA", "DIALECT"):
            pr_rows.append(pair((r, first)))
        print(f"[RQ1] {i}/{len(recs)} pairs complete", flush=True)
    pd.DataFrame(pw_rows).to_csv(out / "pointwise.csv", index=False)
    pd.DataFrame(pr_rows).to_csv(out / "pairwise.csv", index=False)

    print(f"[done] raw results in {out}/ -> now run: python src/rq1_analyze.py --out {out}")


if __name__ == "__main__":
    main()
