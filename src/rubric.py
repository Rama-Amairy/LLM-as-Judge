"""RQ2 criterion differences and optional exploratory RQ3 on the same questions."""
import pandas as pd

from data import DIALECTS, VARIETIES, arguments, load_sample, start_run
from judges import call
from prompts import rubric_prompt, parse_rubric, CRITERIA


def summarize(df, out):
    from rq1_analyze import holm, wilcoxon_p, boot_ci

    refs = df[df.kind == "reference"]
    baseline = refs[refs.condition == "B0"]
    rows = []
    for metric in CRITERIA:
        w = baseline.pivot(index="question_id", columns="variety", values=metric)
        for dialect in DIALECTS:
            x = (w.msa - w[dialect]).to_numpy(float)
            lo, hi = boot_ci(x)
            rows.append(dict(dialect=dialect, criterion=metric, n=len(x), gap=x.mean(),
                             p=wilcoxon_p(x), ci95_lo=lo, ci95_hi=hi,
                             dz=x.mean()/x.std(ddof=1) if len(x)>1 and x.std() else None))
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p.tolist())
    table.sort_values("gap", key=abs, ascending=False).to_csv(out / "criteria.csv", index=False)
    if "B1" not in set(df.condition):
        return
    # For each question compare the reference score to each of its two alternatives.
    keys = ["question_id", "condition", "variety"]
    alt = df[df.kind != "reference"].merge(refs[keys + ["score"]], on=keys,
                                           suffixes=("", "_ref"), validate="many_to_one")
    alt["win"] = alt.score_ref > alt.score
    rates = alt.groupby(keys).win.mean().groupby(["condition", "variety"]).mean().unstack()
    scores = refs.groupby(["condition", "variety"]).score.mean().unstack()
    changes = []
    for dialect in DIALECTS:
        gap = scores.msa - scores[dialect]
        changes.append(dict(dialect=dialect, n=baseline.question_id.nunique(),
                            gap_B0=gap.B0, gap_B1=gap.B1, reduction=abs(gap.B0)-abs(gap.B1),
                            quality_msa_B0=rates.msa.B0, quality_msa_B1=rates.msa.B1,
                            quality_dialect_B0=rates[dialect].B0, quality_dialect_B1=rates[dialect].B1))
    pd.DataFrame(changes).to_csv(out / "quality.csv", index=False)


def plan(rows, compare):
    for i, r in enumerate(rows):
        for j, v in enumerate(VARIETIES):
            conditions = ["B0", "B1"] if compare else ["B0"]
            if (i + j) % 2:
                conditions.reverse()
            for condition in conditions:
                yield rubric_prompt(r["question"], r[v], condition), dict(
                    question_id=r["question_id"], kind=r["kind"], variety=v, condition=condition)


def main():
    args = arguments(rubric=True)
    sample = load_sample(args.n, args.with_distractors)
    jobs = list(plan(sample, args.with_distractors))
    texts = [prompt for prompt, _ in jobs]
    if len(set(texts)) != len(jobs):
        raise SystemExit("Repeated prompts. Check the sample.")
    task = "rq3" if args.with_distractors else "rq2"
    print(f"{args.cfg['model']} | {task} | {args.n} questions | {len(jobs)} requests before cache")
    if args.dry_run:
        print("Offline check passed. No requests sent.")
        return
    out, judge, cache = start_run(args, task, sample, texts)
    results = []
    for i, (prompt, info) in enumerate(jobs, 1):
        key = f"{info['question_id']}:{info['kind']}:{info['variety']}"
        raw = call(judge, prompt, dict(task="rubric", pair_id=key), cache)
        results.append(dict(judge=judge.name, **info, **parse_rubric(raw)))
        print(f"[{task}] {i}/{len(jobs)} {key} {info['condition']}", flush=True)
    df = pd.DataFrame(results)
    df.to_csv(out / "scores.csv", index=False)
    summarize(df, out)
    print(f"[done] {out}/")


if __name__ == "__main__":
    main()
