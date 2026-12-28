"""RQ2 and RQ3 on a common sample with correct and distractor completions."""
import argparse
import json
from pathlib import Path

import pandas as pd

from data import DEFAULT_COUNTRIES, build_pairs
from judges import Cache, GENERATION, ROOT, call, make_judge, validate_model
from prompts import rubric_prompt, parse_rubric, CRITERIA


def summarize(df, out):
    from rq1_analyze import holm, wilcoxon_p, boot_ci
    rows, changes = [], []
    for country, g in df.groupby("country"):
        correct = g[g.is_correct]
        baseline = correct[correct.condition == "B0"]
        for metric in CRITERIA:
            w = baseline.pivot(index="pair_id", columns="variety", values=metric)
            x = (w.MSA - w.DIALECT).to_numpy(float)
            rows.append(dict(country=country, criterion=metric, n=len(x), gap=x.mean(),
                             p=wilcoxon_p(x), ci_low_high=boot_ci(x),
                             dz=x.mean()/x.std(ddof=1) if len(x)>1 and x.std() else None))
        for condition, block in g.groupby("condition"):
            w = block[block.is_correct].pivot(index="pair_id", columns="variety", values="score")
            gap = (w.MSA - w.DIALECT).mean()
            row = dict(country=country, condition=condition, n=len(w), gap=gap, abs_gap=abs(gap))
            for variety, group in block.groupby("variety"):
                wins = []
                for _, dialogue in group.groupby("sample_id"):
                    good = dialogue[dialogue.is_correct].score.item()
                    wins.append((good > dialogue[~dialogue.is_correct].score).mean())
                row["quality_"+variety] = sum(wins)/len(wins)
            changes.append(row)
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p.tolist())
    table.sort_values("gap", key=abs, ascending=False).to_csv(out/"criteria.csv", index=False)
    pd.DataFrame(changes).to_csv(out/"quality.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/gemini_rubric"))
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--countries", default=",".join(DEFAULT_COUNTRIES))
    ap.add_argument("--only", default="gemini")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    configs = json.loads((ROOT/"config/judges.json").read_text())
    cfg = next((c for c in configs if args.only in (c["name"], c["model"])), None)
    if not cfg or args.n < 1:
        ap.error("Choose a configured judge and a positive sample size")
    validate_model(cfg)
    countries = args.countries.split(",")
    if len(set(countries)) != len(countries):
        ap.error("Each country must appear only once.")
    pairs = build_pairs(countries, args.n, 42, "all")
    if len(pairs) != args.n * len(countries) * 3 or not pairs.pair_id.is_unique:
        ap.error("Insufficient distinct complete dialogues. Reduce --n.")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, text in [("run.json", json.dumps([cfg, GENERATION, "rubric", args.n, countries])),
                       ("pairs.csv", pairs.to_csv(index=False))]:
        path = out/name
        if path.exists() and path.read_text() != text:
            ap.error("Use a separate output directory")
        path.write_text(text)
    print(f"{len(pairs)*4} planned requests for B0 + B1")
    if args.dry_run:
        return
    judge = make_judge(cfg)
    cache = Cache(out/"cache.jsonl")
    rows = []
    for i, pair in enumerate(pairs.itertuples()):
        for condition in (("B0","B1") if i%2 == 0 else ("B1","B0")):
            for variety, dialogue, reply in [("MSA", pair.msa_dialogue, pair.msa_reply),
                                             ("DIALECT", pair.dia_dialogue, pair.dia_reply)]:
                raw = call(judge, rubric_prompt(dialogue, reply, condition),
                           dict(task="rubric", pair_id=pair.pair_id), cache)
                rows.append(dict(pair_id=pair.pair_id, country=pair.country,
                                 sample_id=pair.sample_id, is_correct=pair.is_correct,
                                 variety=variety, condition=condition, **parse_rubric(raw)))
        print(f"[B0 + B1] {i+1}/{len(pairs)} pairs complete", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out/"scores.csv", index=False)
    summarize(df, out)
    print(f"[done] scores, criteria and quality saved in {out}/")


if __name__ == "__main__":
    main()
