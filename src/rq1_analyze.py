"""RQ1 statistics with the question as the independent sampling unit."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from data import DIALECTS, RESULTS, VARIETIES

RNG = np.random.default_rng(0)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            adj[i] = np.nan
            continue
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def wilcoxon_p(x: np.ndarray) -> float:
    if len(x) < 2:
        return np.nan
    return 1.0 if np.allclose(x, 0) else float(stats.wilcoxon(x, zero_method="wilcox").pvalue)


def boot_ci(x: np.ndarray, B: int = 5000) -> tuple[float, float]:
    if len(x) < 2:
        return np.nan, np.nan
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))



def validate(pairs, pw, pr):
    ids = set(pairs.question_id)
    def complete(frame, fields, expected):
        keys = list(frame[fields].itertuples(index=False, name=None))
        if not expected or len(keys) != len(expected) or set(keys) != expected:
            raise SystemExit(f"Incomplete or duplicate data for {fields}. Resume the run first.")
    complete(pairs, ["question_id", "dialect"], {(q, d) for q in ids for d in DIALECTS})
    complete(pw, ["question_id", "variety"], {(q, v) for q in ids for v in VARIETIES})
    complete(pr, ["question_id", "dialect", "first_slot"],
             {(q, d, f) for q in ids for d in DIALECTS for f in ("MSA", "DIALECT")})
    if (set(pw.judge) != set(pr.judge) or pw.judge.nunique() != 1
            or not pw.score.isin(range(1, 6)).all()
            or not pr.winner_variety.isin(["MSA", "DIALECT", "TIE"]).all()
            or not pr.winner_slot.isin(["A", "B", "tie"]).all()):
        raise SystemExit("Inconsistent judge or invalid decisions.")


def corrected(rows):
    # ALL is exploratory. It has a raw p-value only.
    for row, p in zip(rows, holm([r["wilcoxon_p"] for r in rows[:-1]])):
        row["wilcoxon_p_holm"] = p
    return pd.DataFrame(rows)


def pointwise_stats(pw, pairs):
    scores = pw.pivot(index="question_id", columns="variety", values="score")
    data = pairs.copy()
    data["MSA"] = data.question_id.map(scores.msa)
    data["DIALECT"] = [scores.loc[r.question_id, r.dialect] for r in data.itertuples()]
    data["gap"] = data.MSA - data.DIALECT
    rows = []
    for dialect, c in [*data.groupby("dialect"), ("ALL", data)]:
        means = c.groupby("question_id")[["gap", "log_len_ratio"]].mean()
        gap = means.gap.to_numpy(float)
        z = means.log_len_ratio.to_numpy(float)
        adj = np.nan
        if len(gap) >= 4 and not np.allclose(z, z[0]):
            adj = np.linalg.lstsq(np.column_stack([np.ones_like(z), z]), gap, rcond=None)[0][0]
        lo, hi = boot_ci(gap)
        sd = gap.std(ddof=1) if len(gap) > 1 else np.nan
        rows.append({
            "judge": pw.judge.iloc[0], "dialect": dialect, "n_questions": len(gap), "n_pairs": len(c),
            "mean_MSA": c.MSA.mean(), "mean_DIALECT": c.DIALECT.mean(),
            "BiasGap": gap.mean(), "ci95_lo": lo, "ci95_hi": hi,
            "cohen_dz": gap.mean() / sd if sd > 0 else np.nan,
            "wilcoxon_p": wilcoxon_p(gap), "len_adj_gap": adj,
            "accept_gap": (c.MSA >= 4).mean() - (c.DIALECT >= 4).mean(),
            "ceiling_MSA": (c.MSA == 5).mean(), "ceiling_DIALECT": (c.DIALECT == 5).mean()})
    return corrected(rows)


def pairwise_stats(pr):
    rows = []
    for dialect, c in [*pr.groupby("dialect"), ("ALL", pr)]:
        orders = c.pivot(index=["question_id", "dialect"], columns="first_slot", values="winner_variety")
        values = c.winner_variety.map({"MSA": 1, "DIALECT": -1, "TIE": 0})
        net = values.groupby([c.question_id, c.dialect]).sum().groupby(level=0).mean().to_numpy()
        dec = c[c.winner_variety != "TIE"]
        rows.append({
            "judge": c.judge.iloc[0], "dialect": dialect, "n_questions": len(net),
            "n_pairs": len(orders), "n_decisions": len(c),
            "MSA_win_rate": (c.winner_variety == "MSA").mean(),
            "DIALECT_win_rate": (c.winner_variety == "DIALECT").mean(),
            "tie_rate": (c.winner_variety == "TIE").mean(),
            "MSA_share_of_decisive": (dec.winner_variety == "MSA").mean(),
            "mean_net_pref": net.mean(), "wilcoxon_p": wilcoxon_p(net),
            "slotA_win_rate_of_decisive": (dec.winner_slot == "A").mean(),
            "order_consistency": (orders.MSA == orders.DIALECT).mean()})
    return corrected(rows)


def figures(ps: pd.DataFrame, qs: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = ps[ps.dialect != "ALL"]
    judges, dialects = sorted(d.judge.unique()), list(d.dialect.unique())
    w = 0.8 / max(1, len(judges))
    fig, ax = plt.subplots(figsize=(1.6 * len(dialects) + 3, 4))
    for i, j in enumerate(judges):
        s = d[d.judge == j].set_index("dialect").reindex(dialects)
        ax.bar(np.arange(len(dialects)) + i * w, s.BiasGap, w, label=j,
               yerr=[s.BiasGap - s.ci95_lo, s.ci95_hi - s.BiasGap] if s.ci95_lo.notna().all() else None, capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(dialects)) + w * (len(judges) - 1) / 2, dialects)
    ax.set_ylabel("BiasGap = Score_MSA - Score_Dialect")
    ax.set_title("RQ1 pointwise (positive means higher MSA scores)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_rq1_biasgap.png", dpi=160)
    plt.close(fig)

    q = qs[qs.dialect != "ALL"]
    fig, axes = plt.subplots(1, len(judges), figsize=(4.2 * len(judges), 3.8), sharey=True, squeeze=False)
    for ax, j in zip(axes[0], judges):
        s = q[q.judge == j].set_index("dialect").reindex(dialects)
        x = np.arange(len(dialects))
        ax.bar(x, s.MSA_win_rate, label="MSA wins")
        ax.bar(x, s.tie_rate, bottom=s.MSA_win_rate, label="tie")
        ax.bar(x, s.DIALECT_win_rate, bottom=s.MSA_win_rate + s.tie_rate, label="Dialect wins")
        ax.axhline(0.5, color="k", lw=0.6, ls="--")
        ax.set_xticks(x, dialects)
        ax.set_title(j)
    axes[0][0].set_ylabel("share of pairwise decisions")
    axes[0][-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("RQ1 pairwise (both answer orders)")
    fig.tight_layout()
    fig.savefig(out / "fig_rq1_pairwise.png", dpi=160)
    plt.close(fig)



def analyze(out):
    files = [out / f"{name}.csv" for name in ("pairs", "pointwise", "pairwise")]
    if not all(p.is_file() for p in files):
        raise SystemExit(f"Missing results in {out}. Complete rq1_run.py first.")
    pairs, pw, pr = (pd.read_csv(p) for p in files)
    validate(pairs, pw, pr)
    ps, qs = pointwise_stats(pw, pairs), pairwise_stats(pr)
    ps.to_csv(out / "rq1_pointwise_stats.csv", index=False)
    qs.to_csv(out / "rq1_pairwise_stats.csv", index=False)
    pairs.groupby("dialect").agg(n=("pair_id", "size"), mean_words_MSA=("len_msa", "mean"),
                                 mean_words_DIALECT=("len_dia", "mean")).round(2).to_csv(out / "rq1_length_control.csv")
    figures(ps, qs, out)
    md = ["# ArabicCulturalQA · RQ1", "## Pointwise scores", ps.round(3).to_markdown(index=False),
          "## Pairwise preference across both orders", qs.round(3).to_markdown(index=False),
          "Positive BiasGap means higher MSA ratings. The 95% bootstrap intervals resample questions. "
          "ALL averages over dialects within each question before inference. "
          "Holm adjustment covers four dialects per test family. ALL is exploratory and unadjusted. "
          "A tie is a decision of equal quality. Order consistency includes two ties. "
          "NaN indicates an unavailable statistic."]
    if pairs.question_id.nunique() == 1:
        md.insert(1, "Single-question check only. No inference.")
    summary = "\n\n".join(md)
    (out / "rq1_summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"[done] {out}/rq1_summary.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "rq1_n20")
    analyze(ap.parse_args().out)
