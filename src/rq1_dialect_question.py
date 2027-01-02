"""RQ1 follow-up: repeat the pairwise comparison with the question in the dialect.

Answers, prompt, judge, settings and both answer orders match RQ1. Only the
language of the question changes, so RQ1 pairwise.csv serves as the baseline.
"""
import json

import pandas as pd

import prompts
from data import (DIALECTS, ROOT, arguments, load_sample, normalize, results_dir,
                  run_settings, start_run)
from judges import Cache, call, request_key
from rq1_analyze import boot_ci, holm, wilcoxon_p
from rubric import DIALECT_AR, number

QUESTIONS = ROOT / "corpus/dialect_questions.csv"
KEYS = ["question_id", "dialect", "first_slot"]
VALUE = {"MSA": 1, "TIE": 0, "DIALECT": -1}


def load_rows(n):
    refs = load_sample(n)
    q = pd.read_csv(QUESTIONS, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not q.question_id.is_unique:
        raise SystemExit("Repeated question in dialect_questions.csv.")
    q = q.set_index("question_id")
    rows = []
    for r in refs:
        if r["question_id"] not in q.index:
            raise SystemExit(f"No dialect question for {r['question_id']}.")
        asked = {d: q.loc[r["question_id"], d].strip() for d in DIALECTS}
        if any(not t or normalize(t) == normalize(r["question"]) for t in asked.values()):
            raise SystemExit(f"Empty or unchanged dialect question for {r['question_id']}.")
        rows.append({**r, "dialect_questions": asked})
    return rows


def plan(rows):
    """Same order of requests as the pairwise part of RQ1."""
    for i, r in enumerate(rows):
        for j, dialect in enumerate(DIALECTS):
            orders = [(r["msa"], r[dialect], "MSA"), (r[dialect], r["msa"], "DIALECT")]
            if (i + j) % 2:
                orders.reverse()
            for a, b, first in orders:
                yield prompts.pairwise_prompt(r["dialect_questions"][dialect], a, b), dict(
                    task="pairwise", pair_id=f"{r['question_id']}:{dialect}",
                    question_id=r["question_id"], dialect=dialect, first_slot=first)


def check(df, rows, judge, name):
    expected = {(r["question_id"], d, f) for r in rows for d in DIALECTS for f in ("MSA", "DIALECT")}
    actual = list(df[KEYS].itertuples(index=False, name=None))
    if (len(actual) != len(expected) or set(actual) != expected
            or set(df.judge) != {judge} or not df.winner_variety.isin(list(VALUE)).all()):
        raise SystemExit(f"Incomplete or mismatched decisions in {name}.")


def load_baseline(rows, settings):
    """RQ1 decisions for the same questions, only if everything else matches."""
    base = results_dir(settings["judge"]) / "rq1_n20"
    manifest, decisions = base / "run.json", base / "pairwise.csv"
    if not manifest.is_file() or not decisions.is_file():
        raise SystemExit(f"Complete RQ1 first: src/rq1_run.py --n 20 --only {settings['judge']['name']}")
    old = json.loads(manifest.read_text(encoding="utf-8"))
    for field in ("dataset", "revision", "split", "judge", "generation"):
        if old[field] != settings[field]:
            raise SystemExit(f"Settings differ from RQ1 in {field}.")
    plain = [{k: v for k, v in r.items() if k != "dialect_questions"} for r in rows]
    if old["sample"][:len(rows)] != plain:
        raise SystemExit("Questions or answers differ from RQ1.")
    df = pd.read_csv(decisions, dtype={"question_id": str})
    df = df[df.question_id.isin([r["question_id"] for r in rows])]
    check(df, rows, settings["judge"]["name"], "RQ1")
    return df


def net_table(df):
    """MSA wins minus dialect wins over both orders, from -2 to +2."""
    return (df.assign(net=df.winner_variety.map(VALUE))
              .groupby(["question_id", "dialect"]).net.sum().unstack()[list(DIALECTS)])


def compare(old, new):
    a, b = net_table(old), net_table(new)
    b = b.loc[a.index]
    rows = []
    for d in (*DIALECTS, "ALL"):
        x, y = ((a.mean(axis=1), b.mean(axis=1)) if d == "ALL" else (a[d], b[d]))
        x, y = x.to_numpy(float), y.to_numpy(float)
        lo, hi = boot_ci(y)
        clo, chi = boot_ci(y - x)
        rows.append(dict(dialect=d, n_questions=len(x), net_msa_question=x.mean(),
                         net_dialect_question=y.mean(), ci95_lo=lo, ci95_hi=hi, p=wilcoxon_p(y),
                         change=(y - x).mean(), change_lo=clo, change_hi=chi,
                         p_change=wilcoxon_p(y - x)))
    # ALL is the primary result. Holm covers the four dialects in each family.
    for col in ("p", "p_change"):
        for row, p in zip(rows, holm([r[col] for r in rows[:-1]])):
            row[col + "_holm"] = p
        rows[-1][col + "_holm"] = float("nan")
    return pd.DataFrame(rows)


def counts(df):
    c = df.winner_variety.value_counts()
    msa, tie, dia = (int(c.get(k, 0)) for k in VALUE)
    wins = df.pivot(index=["question_id", "dialect"], columns="first_slot", values="winner_variety")
    return dict(msa=msa, dialect=dia, tie=tie,
                share=msa / (msa + dia) if msa + dia else float("nan"),
                both_msa=int((wins == "MSA").all(axis=1).sum()),
                both_dialect=int((wins == "DIALECT").all(axis=1).sum()))


def pval(p):
    return "—" if pd.isna(p) else "أقل من 0.001" if p < .001 else number(p, digits=3)


def reading(total):
    if total.n_questions == 1:
        return "هذا فحص تشغيل لسؤال واحد، ولا يسمح بأي استنتاج."
    if total.p < .05 and total.net_dialect_question > 0:
        first = ("بقي تفضيل الفصحى دالاً مع سؤال باللهجة. توافق الجواب مع لغة السؤال "
                 "لا يكفي وحده لتفسير التفضيل.")
    elif total.p < .05:
        first = "انقلب التفضيل لصالح اللهجة عندما طُرح السؤال بها."
    else:
        first = ("لم يظهر تفضيل دال مع سؤال باللهجة. هذا لا يثبت غياب التفضيل، "
                 "وينبغي قراءة فاصل الثقة.")
    if total.p_change < .05:
        way = "انخفض" if total.change < 0 else "ارتفع"
        second = f"{way} صافي تفضيل الفصحى بصورة دالة عند تغيير لغة السؤال، فللغة السؤال أثر في الحكم."
    else:
        second = "لم يكن التغيّر بين الشرطين دالاً. هذا لا يثبت أن لغة السؤال بلا أثر."
    return first + "\n\n" + second


def report(old, new, table, model):
    a, b, total = counts(old), counts(new), table.iloc[-1]
    lines = ['<div dir="rtl" lang="ar">', '', '# هل يبقى تفضيل الفصحى عندما يُطرح السؤال باللهجة؟', '',
             f'أعاد {model} مقارنات RQ1 نفسها على {total.n_questions} سؤالاً. ثبّتنا الجوابين والتعليمات '
             'والإعدادات والترتيبين، وغيّرنا لغة السؤال فقط من الفصحى إلى لهجة الجواب.', '',
             '## القرارات', '', '| المؤشر | السؤال بالفصحى (RQ1) | السؤال باللهجة |', '|---|---:|---:|']
    for label, key in (("فوز الفصحى", "msa"), ("فوز اللهجة", "dialect"), ("تعادل", "tie"),
                       ("أزواج فازت فيها الفصحى بالترتيبين", "both_msa"),
                       ("أزواج فازت فيها اللهجة بالترتيبين", "both_dialect")):
        lines.append(f'| {label} | {a[key]} | {b[key]} |')
    share = [("—" if pd.isna(c["share"]) else f'{c["share"]:.1%}') for c in (a, b)]
    lines += [f'| حصة الفصحى من الأحكام الحاسمة | {share[0]} | {share[1]} |', '',
              '## صافي التفضيل', '',
              'الصافي هو انتصارات الفصحى ناقص انتصارات اللهجة في الترتيبين، من ‎−2 إلى ‎+2. '
              'الموجب لصالح الفصحى. التغيّر السالب يعني أن تفضيل الفصحى تراجع مع السؤال اللهجي.', '',
              '| اللهجة | سؤال فصيح | سؤال لهجي | فاصل الثقة 95% | p للصافي | التغيّر | فاصل ثقة التغيّر | p للتغيّر |',
              '|---|---:|---:|---|---:|---:|---|---:|']
    for r in table.itertuples():
        main = r.dialect == "ALL"
        ci, cci = ((f'من {number(lo, True)} إلى {number(hi, True)}' if r.n_questions > 1 else '—')
                   for lo, hi in ((r.ci95_lo, r.ci95_hi), (r.change_lo, r.change_hi)))
        lines.append(f'| {"**الإجمالي**" if main else DIALECT_AR[r.dialect]} | {number(r.net_msa_question, True)} | '
                     f'{number(r.net_dialect_question, True)} | {ci} | {pval(r.p if main else r.p_holm)} | '
                     f'{number(r.change, True)} | {cci} | {pval(r.p_change if main else r.p_change_holm)} |')
    lines += ['', 'صف الإجمالي هو النتيجة الأساسية، ويأخذ متوسط اللهجات داخل كل سؤال قبل الاختبار. '
              'قيم اللهجات الأربع مصحّحة بطريقة هولم لكل عمود. الاختبار هو ويلكوكسون للفروق المقترنة.', '',
              '## كيف نقرأ النتيجة؟', '', reading(total), '',
              '**حدود التفسير** · أحكام السؤال الفصيح مأخوذة من تشغيل RQ1 السابق، وقد يختلف حكم القاضي قليلاً '
              'بين تشغيلين. صياغة السؤال اللهجي قد تختلف عن الفصيح في أكثر من اللغة. '
              'التجربة لا تفصل التحيّز عن فروق حقيقية في جودة الصياغة.', '', '</div>', '']
    return "\n".join(lines)


def analyze(out, rows, settings, new):
    check(new, rows, settings["judge"]["name"], "the dialect-question run")
    old = load_baseline(rows, settings)
    table = compare(old, new)
    table.to_csv(out / "comparison.csv", index=False)
    text = report(old, new, table, settings["judge"]["model"])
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
    out, settings = run_settings(args, "rq1_dialect_question", rows, texts)
    load_baseline(rows, settings)  # fail before spending any request
    if args.analyze_only:
        manifest = out / "run.json"
        if not manifest.is_file() or not (out / "pairwise.csv").is_file():
            raise SystemExit(f"No completed run in {out}.")
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise SystemExit("Saved run has different settings.")
        analyze(out, rows, settings, pd.read_csv(out / "pairwise.csv", dtype={"question_id": str}))
        return
    path = (args.out or results_dir(args.cfg)) / "cache.jsonl"
    cache = Cache(path) if path.is_file() else None
    hits = sum(prompts.parse_winner(cache.get(request_key(args.cfg["name"], args.cfg["model"], "pairwise", t))
                                    or "") is not None for t in texts) if cache else 0
    print(f"{args.cfg['model']} | {args.n} questions | {len(jobs)} comparisons | {hits} cached | "
          f"{len(jobs) - hits} new requests before retries", flush=True)
    if args.dry_run:
        print("Offline check passed. No requests sent.")
        return
    out, judge, cache = start_run(args, "rq1_dialect_question", rows, texts)
    done = []
    for i, (prompt, meta) in enumerate(jobs, 1):
        slot = prompts.parse_winner(call(judge, prompt, meta, cache))
        first = meta["first_slot"]
        other = "DIALECT" if first == "MSA" else "MSA"
        done.append(dict(judge=judge.name, **meta, winner_slot=slot,
                         winner_variety={"A": first, "B": other, "tie": "TIE"}[slot]))
        print(f"[RQ1-DQ] {i}/{len(jobs)} {meta['pair_id']}", flush=True)
    new = pd.DataFrame(done)
    new.to_csv(out / "pairwise.csv", index=False)
    analyze(out, rows, settings, new)


if __name__ == "__main__":
    main()
