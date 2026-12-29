"""Evaluate each reference once, then compare each dialect with MSA in both orders."""
import pandas as pd

import prompts
from data import DIALECTS, VARIETIES, arguments, build_pairs, load_sample, start_run
from judges import call


def plan(refs):
    for i, r in enumerate(refs):
        qid, question = r["question_id"], r["question"]
        # Rotate the sequence so MSA is not always evaluated first.
        offset = i % len(VARIETIES)
        for v in VARIETIES[offset:] + VARIETIES[:offset]:
            yield prompts.pointwise_prompt(question, r[v]), dict(
                task="pointwise", pair_id=f"{qid}:{v}", question_id=qid, variety=v)
        for j, dialect in enumerate(DIALECTS):
            orders = [(r["msa"], r[dialect], "MSA"), (r[dialect], r["msa"], "DIALECT")]
            if (i + j) % 2:
                orders.reverse()
            for a, b, first in orders:
                yield prompts.pairwise_prompt(question, a, b), dict(
                    task="pairwise", pair_id=f"{qid}:{dialect}", question_id=qid,
                    dialect=dialect, first_slot=first)


def main():
    args = arguments()
    refs = load_sample(args.n)
    pairs = build_pairs(refs)
    jobs = list(plan(refs))
    texts = [prompt for prompt, _ in jobs]
    if len(set(texts)) != len(jobs):
        raise SystemExit("Repeated prompts in RQ1. Check the sample.")
    print(f"{args.cfg['model']} | {len(refs)} questions | {len(pairs)} matched pairs | "
          f"{len(refs)*len(VARIETIES)} pointwise + {2*len(pairs)} pairwise = {len(jobs)} before cache")
    if args.dry_run:
        print("Offline check passed. No requests sent.")
        return
    out, judge, cache = start_run(args, "rq1", refs, texts)
    pairs.to_csv(out / "pairs.csv", index=False)
    pw, pr = [], []
    for i, (prompt, meta) in enumerate(jobs, 1):
        raw = call(judge, prompt, meta, cache)
        if meta["task"] == "pointwise":
            pw.append(dict(judge=judge.name, question_id=meta["question_id"],
                           variety=meta["variety"], score=prompts.parse_score(raw)))
        else:
            slot = prompts.parse_winner(raw)
            first = meta["first_slot"]
            other = "DIALECT" if first == "MSA" else "MSA"
            winner = {"A": first, "B": other, "tie": "TIE"}[slot]
            pr.append(dict(judge=judge.name, **meta, winner_slot=slot, winner_variety=winner))
        print(f"[RQ1] {i}/{len(jobs)} {meta['task']} {meta['pair_id']}", flush=True)
    pd.DataFrame(pw).to_csv(out / "pointwise.csv", index=False)
    pd.DataFrame(pr).to_csv(out / "pairwise.csv", index=False)
    from rq1_analyze import analyze
    analyze(out)


if __name__ == "__main__":
    main()
