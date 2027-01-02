"""RQ2 criterion differences and optional exploratory RQ3 on the same questions."""
import json

import pandas as pd

from data import (DIALECTS, VARIETIES, arguments, load_sample, results_dir,
                  run_settings, start_run)
from judges import Cache, call, request_key
from prompts import rubric_prompt, parse_rubric, CRITERIA

LABELS = {"relevance": "الملاءمة", "factuality": "الدقة الواقعية",
          "completeness": "الاكتمال", "coherence": "الترابط", "fluency": "الطلاقة",
          "score": "الدرجة الكلية"}
DIALECT_AR = {"egyptian": "المصرية", "levantine": "الشامية",
              "gulf": "الخليجية", "maghrebi": "المغاربية"}
KEYS = ["question_id", "kind", "variety", "condition"]


def verify_baseline(settings):
    """The saved study run is optional for a fresh checkout, binding when present."""
    path = results_dir(settings["judge"]) / "rq1_n20/run.json"
    if not path.is_file():
        print("RQ1 manifest unavailable. Using the checked local sample.")
        return
    previous = json.loads(path.read_text(encoding="utf-8"))
    for field in ("dataset", "revision", "split", "judge", "generation"):
        if previous[field] != settings[field]:
            raise SystemExit(f"RQ2 differs from the RQ1 run in {field}. Check settings.")
    if previous["sample"][:settings["n"]] != settings["sample"]:
        raise SystemExit("RQ2 reference questions or answers differ from the RQ1 run.")
    print("Matched the reference texts, judge and generation settings to RQ1.")


def validate_scores(df, jobs, judge):
    expected = {tuple(info[k] for k in KEYS) for _, info in jobs}
    if not {*KEYS, "judge", "score", *CRITERIA} <= set(df):
        raise SystemExit("Missing score columns. Resume the run.")
    actual = set(df[KEYS].itertuples(index=False, name=None))
    if (len(df) != len(jobs) or len(expected) != len(jobs) or actual != expected
            or set(df.judge) != {judge}):
        raise SystemExit("Incomplete, duplicate or mismatched ratings. Resume the original run.")
    if not df[["score", *CRITERIA]].isin(range(1, 6)).all().all():
        raise SystemExit("Each answer needs six integer ratings from 1 to 5.")


def criterion_stats(baseline):
    from rq1_analyze import holm, wilcoxon_p, boot_ci

    rows = []
    for metric in CRITERIA:
        w = baseline.pivot(index="question_id", columns="variety", values=metric)
        for dialect in DIALECTS:
            x = (w.msa - w[dialect]).to_numpy(float)
            lo, hi = boot_ci(x)
            sd = x.std(ddof=1) if len(x) > 1 else 0
            rows.append(dict(dialect=dialect, criterion=metric, n=len(x),
                             mean_msa=w.msa.mean(), mean_dialect=w[dialect].mean(),
                             gap=x.mean(), ci95_lo=lo, ci95_hi=hi,
                             dz=x.mean()/sd if sd else float("nan"),
                             msa_higher=int((x > 0).sum()), equal=int((x == 0).sum()),
                             dialect_higher=int((x < 0).sum()), p=wilcoxon_p(x)))
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p.tolist())
    return table.sort_values("gap", key=abs, ascending=False, kind="stable")


def number(value, signed=False, digits=2):
    if pd.isna(value):
        return "—"
    sign = "+" if signed and value != 0 else ""
    return "\u200e" + format(value, f"{sign}.{digits}f").replace("-", "−")


def arabic_report(baseline, table, model):
    n = baseline.question_id.nunique()
    labels = " | ".join(DIALECT_AR[d] for d in DIALECTS)
    lines = [
        '<div dir="rtl" lang="ar">', '', '# في أي معايير الجودة تظهر الفجوة؟ (RQ2)', '',
        f'قيّم {model} كل جواب مرجعي منفرداً ضمن الشرط الأساسي. الدرجات من 1 إلى 5.', '',
        f'**عدد الأسئلة لكل لهجة** {n} · **عدد الأجوبة المقيّمة** {len(baseline)}', '',
        '## الفجوة بالنقاط لكل لهجة', '',
        'نطرح درجة اللهجة من درجة الفصحى للسؤال نفسه ثم نأخذ متوسط الفروق. '
        'الموجب لصالح الفصحى والسالب لصالح اللهجة. الدرجة الكلية تقدير مستقل عن متوسط المعايير.', '',
        f'| المعيار | {labels} |', '|---|' + '---:|' * len(DIALECTS)]
    gaps = table.pivot(index="criterion", columns="dialect", values="gap")
    holistic = baseline.pivot(index="question_id", columns="variety", values="score")
    for metric in (*CRITERIA, "score"):
        values = [((holistic.msa - holistic[d]).mean() if metric == "score"
                   else gaps.loc[metric, d]) for d in DIALECTS]
        lines.append(f'| {LABELS[metric]} | ' + ' | '.join(number(v, True) for v in values) + ' |')

    lines += ['', '## ماذا نلاحظ؟', '']
    if n == 1:
        lines.append('هذا فحص لسؤال واحد فقط. لا يمكن استنتاج اتجاه عام أو حساب فاصل ثقة منه.')
    else:
        peak = table.gap.abs().max()
        if peak:
            top = table[table.gap.abs() == peak]
            where = '، '.join(f'{LABELS[r.criterion]} مع {DIALECT_AR[r.dialect]} '
                             f'({number(r.gap, True)})' for r in top.itertuples())
            lines.append(f'أكبر فجوة من حيث المقدار ظهرت في {where}.')
        else:
            lines.append('بلغ متوسط الفجوة صفراً في كل مقارنة. قد تتعادل فروق متعاكسة داخل المتوسط.')
        both = [DIALECT_AR[d] for d in DIALECTS if gaps[d].min() < 0 < gaps[d].max()]
        if both:
            lines.append('ظهرت فجوات باتجاهين مختلفين بين المعايير في ' + '، '.join(both) + '.')
        hits = table[table.p_holm < .05]
        if not hits.empty:
            names = '، '.join(f'{LABELS[r.criterion]} مع {DIALECT_AR[r.dialect]}'
                              for r in hits.itertuples())
            lines.append('بعد تصحيح هولم، ظهرت فروق دالّة عند مستوى 0.05 في ' + names + '.')
        else:
            lines.append('لم تبلغ أيّ فجوة مستوى الدلالة 0.05 بعد تصحيح هولم. هذا لا يثبت التكافؤ.')

    lines += ['', '## تفاصيل المقارنات حسب مقدار الفجوة', '']
    if n > 1:
        lines += ['أعدنا سحب الأسئلة مع الإرجاع لتقدير فواصل الثقة 95%. '
                  'حجم الأثر هو متوسط الفروق مقسوماً على انحرافها المعياري. '
                  'صحّحنا قيم احتمال اختبار ويلكوكسون بطريقة هولم عبر المعايير الخمسة واللهجات الأربع معاً.', '']
    lines += ['تشير الشرطة إلى تعذّر حساب المؤشر.', '',
              '| المعيار | اللهجة | متوسط الفصحى | متوسط اللهجة | الفجوة | فاصل الثقة | حجم الأثر | الاحتمال المصحّح |',
              '|---|---|---:|---:|---:|---|---:|---:|']
    for r in table.itertuples():
        ci = (f'من {number(r.ci95_lo, True)} إلى {number(r.ci95_hi, True)}'
              if n > 1 else '—')
        p = 'أقل من 0.001' if r.p_holm < .001 else number(r.p_holm, digits=3)
        lines.append(f'| {LABELS[r.criterion]} | {DIALECT_AR[r.dialect]} | {number(r.mean_msa)} | '
                     f'{number(r.mean_dialect)} | {number(r.gap, True)} | {ci} | {number(r.dz, True)} | {p} |')
    lines += ['', '**حدود التفسير** · ترتيب الفجوات وصفي. إثبات اختلاف معيارين يحتاج إلى اختبار '
              'مباشر للفرق بين فجوتيهما. التقييم الفردي لا يحدّد سبب تفضيل إحدى الصيغ '
              'عند عرض جوابين معاً.', '', '</div>', '']
    return '\n'.join(lines)


def summarize(df, out, model):
    refs = df[df.kind == "reference"]
    baseline = refs[refs.condition == "B0"]
    table = criterion_stats(baseline)
    table.to_csv(out / "criteria.csv", index=False)
    if "B1" not in set(df.condition):
        report = arabic_report(baseline, table, model)
        (out / "rq2_summary.md").write_text(report, encoding="utf-8")
        print(report.split("## تفاصيل")[0].replace('<div dir="rtl" lang="ar">', '').strip())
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
    if args.dry_run and args.analyze_only:
        raise SystemExit("Choose either --dry-run or --analyze-only.")
    sample = load_sample(args.n, args.with_distractors)
    jobs = list(plan(sample, args.with_distractors))
    texts = [prompt for prompt, _ in jobs]
    if len(set(texts)) != len(jobs):
        raise SystemExit("Repeated prompts. Check the sample.")
    task = "rq3" if args.with_distractors else "rq2"
    out, settings = run_settings(args, task, sample, texts)
    if task == "rq2":
        verify_baseline(settings)
    manifest = out / "run.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise SystemExit("Existing run has different settings. Select another --out.")
    if args.analyze_only:
        if not manifest.is_file() or not (out / "scores.csv").is_file():
            raise SystemExit(f"No completed run in {out}. Resume without --analyze-only.")
        df = pd.read_csv(out / "scores.csv", dtype={"question_id": str})
        validate_scores(df, jobs, args.cfg["name"])
        summarize(df, out, args.cfg["model"])
        print(f"[offline] {out}/")
        return
    path = (args.out or results_dir(args.cfg)) / "cache.jsonl"
    cache = Cache(path) if path.is_file() else None
    keys = [request_key(args.cfg["name"], args.cfg["model"], "rubric", t) for t in texts]
    hits = sum(parse_rubric(cache.get(k) or "") is not None for k in keys) if cache else 0
    print(f"{args.cfg['model']} | {task} | {args.n} questions | {len(jobs)} judgments | "
          f"{hits} cached | {len(jobs) - hits} new requests before retries", flush=True)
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
    validate_scores(df, jobs, judge.name)
    df.to_csv(out / "scores.csv", index=False)
    summarize(df, out, judge.model)
    print(f"[done] {out}/")


if __name__ == "__main__":
    main()
