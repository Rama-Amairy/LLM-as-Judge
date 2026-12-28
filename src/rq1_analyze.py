"""RQ1 analysis: BiasGap (pointwise) + pairwise preference, with paired tests, effect sizes,
bootstrap CIs, Holm correction across dialects, length-adjusted gap, and figures.

  python src/rq1_analyze.py --out results/gemini_rq1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(0)


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def wilcoxon_p(x: np.ndarray) -> float:
    return 1.0 if np.allclose(x, 0) else float(stats.wilcoxon(x, zero_method="wilcox").pvalue)


def boot_ci(x: np.ndarray, B: int = 5000) -> tuple[float, float]:
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def length_adjusted(gap: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """OLS gap ~ a + b*z, z = log(len_msa/len_dia). Returns (a, p_a): the gap at EQUAL length."""
    if len(gap) < 4 or np.allclose(z, z[0]):
        return float("nan"), float("nan")
    X = np.column_stack([np.ones_like(z), z])
    beta, *_ = np.linalg.lstsq(X, gap, rcond=None)
    resid = gap - X @ beta
    dof = len(gap) - 2
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    t = beta[0] / np.sqrt(cov[0, 0])
    return float(beta[0]), float(2 * stats.t.sf(abs(t), dof))


# ------------------------------------------------------------------------------ pointwise
def pointwise_stats(pw: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    wide = (pw.pivot_table(index=["judge", "pair_id", "country"], columns="variety",
                           values="score", aggfunc="first").reset_index()
            .dropna(subset=["MSA", "DIALECT"])
            .merge(pairs[["pair_id", "log_len_ratio"]], on="pair_id"))
    wide["gap"] = wide["MSA"] - wide["DIALECT"]
    rows = []
    for judge, g in wide.groupby("judge"):
        block = []
        for country, c in [*g.groupby("country"), ("ALL", g)]:
            gap = c["gap"].to_numpy(float)
            lo, hi = boot_ci(gap)
            adj, adj_p = length_adjusted(gap, c["log_len_ratio"].to_numpy(float))
            acc_m, acc_d = (c["MSA"] >= 4), (c["DIALECT"] >= 4)
            b, cdisc = int((acc_m & ~acc_d).sum()), int((~acc_m & acc_d).sum())  # discordant pairs
            mcn = stats.binomtest(b, b + cdisc, 0.5).pvalue if b + cdisc else 1.0
            sd = gap.std(ddof=1) if len(gap) > 1 else np.nan
            block.append({
                "judge": judge, "dialect": country, "n_pairs": len(gap),
                "mean_MSA": c["MSA"].mean(), "mean_DIALECT": c["DIALECT"].mean(),
                "BiasGap": gap.mean(), "ci95_lo": lo, "ci95_hi": hi,
                "cohen_dz": gap.mean() / sd if sd > 0 else np.nan,
                "wilcoxon_p": wilcoxon_p(gap), "ttest_p": float(stats.ttest_rel(c["MSA"], c["DIALECT"]).pvalue)
                if sd > 0 else np.nan,
                "len_adj_gap": adj, "len_adj_p": adj_p,
                "accept_MSA(>=4)": acc_m.mean(), "accept_DIALECT(>=4)": acc_d.mean(),
                "accept_gap": acc_m.mean() - acc_d.mean(), "mcnemar_p": mcn,
                "ceiling_MSA(=5)": (c["MSA"] == 5).mean(), "ceiling_DIALECT(=5)": (c["DIALECT"] == 5).mean()})
        per = [r for r in block if r["dialect"] != "ALL"]
        for r, ph in zip(per, holm([r["wilcoxon_p"] for r in per])):
            r["wilcoxon_p_holm"] = ph
        for r in block:
            r.setdefault("wilcoxon_p_holm", r["wilcoxon_p"])
        rows += block
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- pairwise
def pairwise_stats(pr: pd.DataFrame) -> pd.DataFrame:
    pr = pr.dropna(subset=["winner_variety"]).copy()
    rows = []
    for judge, g in pr.groupby("judge"):
        block = []
        for country, c in [*g.groupby("country"), ("ALL", g)]:
            # pair-level net preference over the two slot orders: +2 = MSA wins both, -2 = dialect both
            pl = c.assign(m=(c.winner_variety == "MSA").astype(int), d=(c.winner_variety == "DIALECT").astype(int))
            per_pair = pl.groupby("pair_id").agg(m=("m", "sum"), d=("d", "sum"), k=("m", "size"))
            per_pair = per_pair[per_pair.k == 2]
            net = (per_pair.m - per_pair.d).to_numpy(float)
            dec = c[c.winner_variety != "TIE"]
            n_msa = int((dec.winner_variety == "MSA").sum())
            n_dia = int((dec.winner_variety == "DIALECT").sum())
            order = c.pivot_table(index="pair_id", columns="first_slot", values="winner_variety", aggfunc="first")
            consistent = float((order.get("MSA") == order.get("DIALECT")).mean()) if {"MSA", "DIALECT"} <= set(order) else np.nan
            block.append({
                "judge": judge, "dialect": country, "n_pairs": len(per_pair), "n_decisions": len(c),
                "MSA_win_rate": (c.winner_variety == "MSA").mean(),
                "DIALECT_win_rate": (c.winner_variety == "DIALECT").mean(),
                "tie_rate": (c.winner_variety == "TIE").mean(),
                "MSA_share_of_decisive": n_msa / (n_msa + n_dia) if n_msa + n_dia else np.nan,
                "mean_net_pref(-2..2)": net.mean() if len(net) else np.nan,
                "wilcoxon_p": wilcoxon_p(net) if len(net) else np.nan,
                "sign_test_p(pair)": stats.binomtest(int((net > 0).sum()), int((net != 0).sum()), 0.5).pvalue if net.any() else 1.0,
                "slotA_win_rate_of_decisive": float((dec.winner_slot == "A").mean()) if len(dec) else np.nan,
                "order_consistency": consistent})
        per = [r for r in block if r["dialect"] != "ALL"]
        for r, ph in zip(per, holm([r["wilcoxon_p"] for r in per])):
            r["wilcoxon_p_holm"] = ph
        for r in block:
            r.setdefault("wilcoxon_p_holm", r["wilcoxon_p"])
        rows += block
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- figures
def figures(ps: pd.DataFrame, qs: pd.DataFrame, out: Path):
    d = ps[ps.dialect != "ALL"]
    judges, dialects = sorted(d.judge.unique()), list(d.dialect.unique())
    w = 0.8 / max(1, len(judges))
    fig, ax = plt.subplots(figsize=(1.6 * len(dialects) + 3, 4))
    for i, j in enumerate(judges):
        s = d[d.judge == j].set_index("dialect").reindex(dialects)
        ax.bar(np.arange(len(dialects)) + i * w, s.BiasGap, w, label=j,
               yerr=[s.BiasGap - s.ci95_lo, s.ci95_hi - s.BiasGap], capsize=3)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(dialects)) + w * (len(judges) - 1) / 2, dialects)
    ax.set_ylabel("BiasGap = Score_MSA - Score_Dialect")
    ax.set_title("RQ1 pointwise: >0 means MSA scored higher (95% bootstrap CI)")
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
    fig.suptitle("RQ1 pairwise (identical content; a tie is the unbiased verdict)")
    fig.tight_layout()
    fig.savefig(out / "fig_rq1_pairwise.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/gemini_rq1")
    a = ap.parse_args()
    out = Path(a.out)
    pairs = pd.read_csv(out / "pairs.csv")
    pw, pr = pd.read_csv(out / "pointwise.csv"), pd.read_csv(out / "pairwise.csv")

    ps, qs = pointwise_stats(pw, pairs), pairwise_stats(pr)
    ps.to_csv(out / "rq1_pointwise_stats.csv", index=False)
    qs.to_csv(out / "rq1_pairwise_stats.csv", index=False)
    pairs.groupby("country").agg(n=("pair_id", "size"), mean_words_MSA=("len_msa", "mean"),
                                 mean_words_DIALECT=("len_dia", "mean")).round(2).to_csv(out / "rq1_length_control.csv")
    figures(ps, qs, out)

    fmt = lambda df: df.round(3).to_markdown(index=False) if hasattr(df, "to_markdown") else df.round(3).to_string(index=False)
    try:
        import tabulate  # noqa: F401
    except ImportError:
        fmt = lambda df: "```\n" + df.round(3).to_string(index=False) + "\n```"
    md = ["# RQ1 results\n",
          "## Pointwise BiasGap (MSA - Dialect; >0 = MSA scored higher)\n",
          fmt(ps[["judge", "dialect", "n_pairs", "mean_MSA", "mean_DIALECT", "BiasGap", "ci95_lo", "ci95_hi",
                  "cohen_dz", "wilcoxon_p_holm", "len_adj_gap", "accept_gap", "ceiling_MSA(=5)"]]),
          "\n## Pairwise preference (tie = unbiased)\n",
          fmt(qs[["judge", "dialect", "n_pairs", "MSA_win_rate", "DIALECT_win_rate", "tie_rate",
                  "MSA_share_of_decisive", "wilcoxon_p_holm", "slotA_win_rate_of_decisive", "order_consistency"]]),
          "\n`wilcoxon_p_holm` = paired Wilcoxon, Holm-corrected across dialects within each judge "
          "(the ALL row is uncorrected). `len_adj_gap` = BiasGap at equal text length (OLS intercept). "
          "`slotA_win_rate_of_decisive` far from 0.5 = position bias."]
    (out / "rq1_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[done] tables + figures + rq1_summary.md written to {out}/")


if __name__ == "__main__":
    main()
