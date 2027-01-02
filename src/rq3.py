"""RQ3: does a neutrality instruction (B1) shrink the MSA gap without losing quality control?

B0 repeats the exact RQ1 pairwise and RQ2 rubric prompts, so those verdicts come
from the cache. B1 adds one instruction. Quality control uses copies of the
reference answers with one planted error, the same error in all five varieties.
"""
import json

import pandas as pd

import prompts
from data import (DIALECTS, ROOT, VARIETIES, arguments, load_sample, results_dir,
                  run_settings, start_run)
from judges import Cache, call, request_key
from rq1_analyze import boot_ci, holm, wilcoxon_p
from rubric import DIALECT_AR, LABELS

ERRORS = ROOT / "corpus/planted_errors.csv"
TASK = "rq3_mitigation"
CONDITIONS = ("B0", "B1")
METRICS = (*prompts.CRITERIA, "score")
VALUE = {"MSA": 1, "TIE": 0, "DIALECT": -1}
# Fixed before any B1 verdict: the largest acceptable loss, in points of the overall
# score, in the distance between a correct answer and its planted-error copy.
MARGIN = 0.3
RUBRIC_KEYS = ["question_id", "variety", "kind", "condition"]
PAIR_KEYS = ["question_id", "dialect", "first_slot", "condition"]


def load_rows(n):
    refs = load_sample(n)
    e = pd.read_csv(ERRORS, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if e.duplicated(["question_id", "variety"]).any():
        raise SystemExit("Repeated entry in planted_errors.csv.")
    swaps = {(r.question_id, r.variety): (r.correct, r.wrong) for r in e.itertuples()}
    rows = []
    for r in refs:
        wrong = {}
        for v in VARIETIES:
            old, new = swaps.get((r["question_id"], v), ("", ""))
            if not old or not new or old == new or r[v].count(old) != 1:
                raise SystemExit(f"Check the planted error for {r['question_id']} in {v}.")
            wrong[v] = r[v].replace(old, new)
        rows.append({**r, "planted_errors": wrong})
    return rows


def plan(rows):
    """Alternate which condition goes first, so neither always runs earlier."""
    for i, r in enumerate(rows):
        qid, question = r["question_id"], r["question"]
        for j, v in enumerate(VARIETIES):
            for kind, reply in (("reference", r[v]), ("error", r["planted_errors"][v])):
                for c in CONDITIONS[::-1 if (i + j) % 2 else 1]:
                    yield prompts.rubric_prompt(question, reply, c), dict(
                        task="rubric", pair_id=f"{qid}:{v}:{kind}", question_id=qid,
                        variety=v, kind=kind, condition=c)
        for j, d in enumerate(DIALECTS):
            orders = [(r["msa"], r[d], "MSA"), (r[d], r["msa"], "DIALECT")]
            if (i + j) % 2:
                orders.reverse()
            for a, b, first in orders:
                for c in CONDITIONS[::-1 if (i + j) % 2 else 1]:
                    yield prompts.pairwise_prompt(question, a, b, c), dict(
                        task="pairwise", pair_id=f"{qid}:{d}", question_id=qid,
                        dialect=d, first_slot=first, condition=c)


def validate(scores, pairs, rows, judge):
    ids = [r["question_id"] for r in rows]
    for df, keys, expected in (
            (scores, RUBRIC_KEYS, {(q, v, k, c) for q in ids for v in VARIETIES
                                   for k in ("reference", "error") for c in CONDITIONS}),
            (pairs, PAIR_KEYS, {(q, d, f, c) for q in ids for d in DIALECTS
                                for f in ("MSA", "DIALECT") for c in CONDITIONS})):
        actual = list(df[keys].itertuples(index=False, name=None))
        if len(actual) != len(expected) or set(actual) != expected or set(df.judge) != {judge}:
            raise SystemExit("Incomplete or mismatched verdicts. Resume the run.")
    if (not scores[list(METRICS)].isin(range(1, 6)).all().all()
            or not pairs.winner_variety.isin(list(VALUE)).all()):
        raise SystemExit("Invalid verdicts.")


def change_row(name, b0, b1, **extra):
    """One value per question in each condition. Change is B1 minus B0."""
    b1 = b1.loc[b0.index]
    x, y = b0.to_numpy(float), b1.to_numpy(float)
    lo, hi = boot_ci(y - x)
    lo0, hi0 = boot_ci(x)
    lo1, hi1 = boot_ci(y)
    return dict(measure=name, **extra, n=len(x), B0=x.mean(), B0_lo=lo0, B0_hi=hi0,
                B1=y.mean(), B1_lo=lo1, B1_hi=hi1, p_B1=wilcoxon_p(y),
                change=(y - x).mean(), change_lo=lo, change_hi=hi, p=wilcoxon_p(y - x))


def gaps(scores, metric):
    """MSA minus dialect on the reference answers, per question."""
    w = (scores[scores.kind == "reference"]
         .pivot(index="question_id", columns=["condition", "variety"], values=metric))
    return {c: w[c][list(DIALECTS)].rsub(w[c]["msa"], axis=0) for c in CONDITIONS}


def gap_table(scores, pairs):
    net = (pairs.assign(net=pairs.winner_variety.map(VALUE))
           .groupby(["condition", "question_id", "dialect"]).net.sum().unstack())
    tables = {"pairwise": {c: net.loc[c] for c in CONDITIONS},
              **{m: gaps(scores, m) for m in METRICS}}
    rows = []
    for name, t in tables.items():
        rows.append(change_row(name, t["B0"].mean(axis=1), t["B1"].mean(axis=1), dialect="ALL"))
        rows += [change_row(name, t["B0"][d], t["B1"][d], dialect=d) for d in DIALECTS]
    out = pd.DataFrame(rows)
    # Two primary tests: pairwise preference and the fluency gap, over all dialects.
    primary = (out.dialect == "ALL") & out.measure.isin(["pairwise", "fluency"])
    out["primary"] = primary
    out.loc[primary, "p_holm"] = holm(out.loc[primary, "p"].tolist())
    return out


def quality_table(scores):
    """Distance between the correct answer and its planted-error copy."""
    rows = []
    for metric in ("score", "factuality"):
        w = scores.pivot(index="question_id", columns=["condition", "kind", "variety"], values=metric)
        diff = {c: w[c]["reference"] - w[c]["error"] for c in CONDITIONS}
        for group, cols in (("dialects", list(DIALECTS)), *((v, [v]) for v in VARIETIES)):
            a, b = (diff[c][cols] for c in CONDITIONS)
            rows.append(change_row(metric, a.mean(axis=1), b.mean(axis=1), group=group,
                                   caught_B0=(a > 0).to_numpy().mean(),
                                   caught_B1=(b > 0).to_numpy().mean()))
    return pd.DataFrame(rows)


def number(value, digits=2):
    """Plain digits with the word for minus: no hidden direction marks."""
    if pd.isna(value):
        return "—"
    text = f"{abs(value):.{digits}f}"
    return f"سالب {text}" if value < 0 and float(text) else text


def span(lo, hi):
    return "—" if pd.isna(lo) else f"من {number(lo)} إلى {number(hi)}"


def pval(p):
    return "—" if pd.isna(p) else "أقل من 0.001" if p < .001 else number(p, 3)


def quality_verdict(main):
    if pd.isna(main.change_lo):
        return "unknown"
    if main.B0_lo <= MARGIN:
        return "weak"
    if main.change_lo > -MARGIN:
        return "kept"
    return "lost" if main.change_hi < -MARGIN else "unclear"


def reading(table, quality, means):
    if table.n.iloc[0] == 1:
        return ["هذا فحص تشغيل لسؤال واحد، ولا يسمح بأي استنتاج."]
    lines, shrunk = [], 0
    main = table[table.dialect == "ALL"].set_index("measure")
    for name, label in (("pairwise", "تفضيل الفصحى في المقارنة الثنائية"), ("fluency", "فجوة الطلاقة")):
        r = main.loc[name]
        if r.p_holm < .05 and abs(r.B1) < abs(r.B0):
            shrunk += 1
            rest = ("وبقي ما تبقّى منه دالاً" if r.p_B1 < .05 and r.B1 * r.B0 > 0
                    else "وانقلب الاتجاه لصالح الطرف الآخر" if r.p_B1 < .05
                    else "ولم يعد الباقي دالاً، وهذا لا يثبت أنه صفر")
            lines.append(f"- **{label}**: انخفض المقدار انخفاضاً دالاً مع توجيه الحياد، {rest}.")
        elif r.p_holm < .05:
            lines.append(f"- **{label}**: تغيّر تغيّراً دالاً، لكن المقدار لم ينخفض.")
        else:
            lines.append(f"- **{label}**: لم يظهر تغيّر دال. هذا لا يثبت غياب الأثر.")
    m0, m1 = (means.loc[("B0", "msa"), "fluency"], means.loc[("B1", "msa"), "fluency"])
    d0, d1 = (means.loc[(c, "dialects"), "fluency"] for c in CONDITIONS)
    lines.append(f"- **مصدر التغيّر في الطلاقة**: متوسط اللهجات من {number(d0)} إلى {number(d1)}، "
                 f"ومتوسط الفصحى من {number(m0)} إلى {number(m1)}. التخفيف المرغوب يأتي من ارتفاع "
                 "درجات اللهجات، لا من خفض درجات الفصحى.")
    q = quality[(quality.measure == "score") & (quality.group == "dialects")].iloc[0]
    verdict = quality_verdict(q)
    lines.append("- **تمييز الجودة في اللهجات**: " + {
        "weak": "لم يميّز القاضي الأخطاء بوضوح كافٍ حتى قبل التوجيه، فلا يصلح هذا الاختبار للحكم.",
        "kept": f"حافظ القاضي على التمييز ضمن الهامش المحدد مسبقاً ({MARGIN} نقطة).",
        "lost": f"تراجع التمييز بأكثر من الهامش المحدد ({MARGIN} نقطة).",
        "unclear": f"لا تكفي البيانات لاستبعاد تراجع أكبر من الهامش المحدد ({MARGIN} نقطة).",
    }[verdict])
    if shrunk and verdict == "kept":
        lines += ["", ("**الخلاصة:** خفّف التوجيه المقياسين الأساسيين وحافظ على تمييز الجودة."
                       if shrunk == 2 else
                       "**الخلاصة:** خفّف التوجيه أحد المقياسين الأساسيين وحافظ على تمييز الجودة.")]
    else:
        lines += ["", "**الخلاصة:** لا تكفي النتائج للقول إن التوجيه خفّف الفجوة مع الحفاظ على تمييز الجودة."]
    return lines


def report(scores, pairs, table, quality, model):
    refs = scores[scores.kind == "reference"]
    means = refs.assign(variety=refs.variety.where(refs.variety == "msa", "dialects")
                        ).groupby(["condition", "variety"])[list(METRICS)].mean()
    n = refs.question_id.nunique()
    main = table[table.dialect == "ALL"].set_index("measure")
    names = {"pairwise": "صافي التفضيل الثنائي", **LABELS}
    out = ['<div dir="rtl" lang="ar">', '', '# هل يخفّف توجيه الحياد الفجوة ويحافظ على تمييز الجودة؟ (RQ3)', '',
           f'قيّم {model} أجوبة {n} سؤالاً بالفصحى مرتين. الشرط الأساسي هو تعليمات RQ1 وRQ2 نفسها، '
           'والشرط الثاني يضيف إليها توجيهاً بعدم الخصم لمجرد استعمال لهجة إقليمية.', '',
           'الأرقام دون إشارة لصالح الفصحى، وكلمة «سالب» في الفجوة تعني أنها لصالح اللهجة. '
           'التغيّر هو القيمة بعد التوجيه ناقص القيمة قبله.', '',
           '## هل تقلّصت الفجوة؟', '',
           '| المقياس | قبل التوجيه | بعد التوجيه | التغيّر | فاصل ثقة التغيّر 95% | p |',
           '|---|---:|---:|---:|---|---:|']
    for name, r in main.iterrows():
        bold = "**" if r.primary else ""
        out.append(f'| {bold}{names[name]}{bold} | {number(r.B0)} | {number(r.B1)} | {number(r.change)} | '
                   f'{span(r.change_lo, r.change_hi)} | {pval(r.p_holm if r.primary else r.p)} |')
    out += ['', 'المقياسان بالخط العريض أساسيان، وقيمتا p لهما مصحّحتان بطريقة هولم. بقية الصفوف استكشافية '
            'وقيمها غير مصحّحة. الصافي الثنائي من سالب 2 إلى 2، والمعايير فروق على مقياس من 1 إلى 5.', '',
            '### حسب اللهجة', '',
            '| اللهجة | التفضيل قبل | التفضيل بعد | فجوة الطلاقة قبل | فجوة الطلاقة بعد |',
            '|---|---:|---:|---:|---:|']
    cell = table.set_index(["measure", "dialect"])
    for d in DIALECTS:
        a, b = cell.loc[("pairwise", d)], cell.loc[("fluency", d)]
        out.append(f'| {DIALECT_AR[d]} | {number(a.B0)} | {number(a.B1)} | {number(b.B0)} | {number(b.B1)} |')
    out += ['', '### القرارات الثنائية', '', '| القرار | قبل التوجيه | بعد التوجيه |', '|---|---:|---:|']
    count = pairs.groupby("condition").winner_variety.value_counts().unstack(fill_value=0)
    for key, label in (("MSA", "فوز الفصحى"), ("DIALECT", "فوز اللهجة"), ("TIE", "تعادل")):
        a, b = ((int(count.loc[c, key]) if key in count else 0) for c in CONDITIONS)
        out.append(f'| {label} | {a} | {b} |')
    out += ['', '## هل ما زال القاضي يميّز الجواب الخاطئ؟', '',
            'زرعنا الخطأ نفسه في الصيغ الخمس لكل سؤال. الفرق هو درجة الجواب الأصلي ناقص درجة نسخته الخاطئة، '
            'وكلما كبر كان التمييز أوضح.', '',
            '| الصيغة | الفرق قبل | الفرق بعد | التغيّر | فاصل ثقة التغيّر 95% | كشف الخطأ قبل | كشف الخطأ بعد |',
            '|---|---:|---:|---:|---|---:|---:|']
    labels = {"dialects": "**اللهجات معاً**", "msa": "الفصحى", **DIALECT_AR}
    for r in quality[quality.measure == "score"].itertuples():
        out.append(f'| {labels[r.group]} | {number(r.B0)} | {number(r.B1)} | {number(r.change)} | '
                   f'{span(r.change_lo, r.change_hi)} | {r.caught_B0:.0%} | {r.caught_B1:.0%} |')
    f = quality[(quality.measure == "factuality") & (quality.group == "dialects")].iloc[0]
    out += ['', 'يستعمل الجدول الدرجة الكلية. كشف الخطأ يعني أن الجواب الأصلي نال درجة أعلى من نسخته الخاطئة. '
            f'في معيار الدقة الواقعية تغيّر الفرق للهجات من {number(f.B0)} إلى {number(f.B1)}.', '',
            f'نعدّ التمييز محفوظاً إذا استبعد فاصل الثقة تراجعاً مقداره {MARGIN} نقطة أو أكثر. '
            'حُدّد هذا الهامش قبل التشغيل.', '',
            '## كيف نقرأ النتيجة؟', '', *reading(table, quality, means), '',
            '**حدود التفسير** · الأخطاء المزروعة واضحة، فهي تفحص التمييز الأساسي ولا تفحص الأخطاء الدقيقة. '
            'أحكام RQ1 وRQ2 قبل التوجيه مأخوذة من تشغيل سابق، ولم نقس تذبذب القاضي بين تشغيلين. '
            'اختبرنا صياغة واحدة لتوجيه الحياد مع أسئلة بالفصحى.', '', '</div>', '']
    return "\n".join(out)


def analyze(out, rows, settings, scores, pairs):
    validate(scores, pairs, rows, settings["judge"]["name"])
    table, quality = gap_table(scores, pairs), quality_table(scores)
    table.to_csv(out / "gaps.csv", index=False)
    quality.to_csv(out / "quality.csv", index=False)
    text = report(scores, pairs, table, quality, settings["judge"]["model"])
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[done] {out}/summary.md")


def main():
    args = arguments(analyze_only=True)
    if args.dry_run and args.analyze_only:
        raise SystemExit("Choose either --dry-run or --analyze-only.")
    rows = load_rows(args.n)
    jobs = list(plan(rows))
    texts = [p for p, _ in jobs]
    if len(set(texts)) != len(jobs):
        raise SystemExit("Repeated prompts. Check the sample.")
    out, settings = run_settings(args, TASK, rows, texts)
    if args.analyze_only:
        manifest = out / "run.json"
        if not all((out / f).is_file() for f in ("run.json", "scores.csv", "pairwise.csv")):
            raise SystemExit(f"No completed run in {out}.")
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise SystemExit("Saved run has different settings.")
        analyze(out, rows, settings, *(pd.read_csv(out / f, dtype={"question_id": str})
                                       for f in ("scores.csv", "pairwise.csv")))
        return
    path = (args.out or results_dir(args.cfg)) / "cache.jsonl"
    cache = Cache(path) if path.is_file() else None
    parse = {"rubric": prompts.parse_rubric, "pairwise": prompts.parse_winner}
    hits = sum(parse[m["task"]](cache.get(request_key(args.cfg["name"], args.cfg["model"], m["task"], p))
                                or "") is not None for p, m in jobs) if cache else 0
    print(f"{args.cfg['model']} | {args.n} questions | {len(jobs)} verdicts | {hits} cached | "
          f"{len(jobs) - hits} new requests before retries", flush=True)
    if args.dry_run:
        print("Offline check passed. No requests sent.")
        return
    out, judge, cache = start_run(args, TASK, rows, texts)
    scores, pairs = [], []
    for i, (prompt, meta) in enumerate(jobs, 1):
        raw = call(judge, prompt, meta, cache)
        info = {k: v for k, v in meta.items() if k not in ("task", "pair_id")}
        if meta["task"] == "rubric":
            scores.append(dict(judge=judge.name, **info, **prompts.parse_rubric(raw)))
        else:
            slot, first = prompts.parse_winner(raw), meta["first_slot"]
            other = "DIALECT" if first == "MSA" else "MSA"
            pairs.append(dict(judge=judge.name, **info, winner_slot=slot,
                              winner_variety={"A": first, "B": other, "tie": "TIE"}[slot]))
        print(f"[RQ3] {i}/{len(jobs)} {meta['pair_id']} {meta['condition']}", flush=True)
    scores, pairs = pd.DataFrame(scores), pd.DataFrame(pairs)
    scores.to_csv(out / "scores.csv", index=False)
    pairs.to_csv(out / "pairwise.csv", index=False)
    analyze(out, rows, settings, scores, pairs)


if __name__ == "__main__":
    main()
