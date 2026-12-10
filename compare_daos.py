import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from pathlib import Path

OUT = Path("cross_dao/governance_frontier")

df = pd.read_csv(
    OUT / "governance_landscape.csv"
)

df = df[df.validated == True].copy()

assert df.proposal_id.nunique() == 113
assert len(df) == 113 * 101

summary = []
comparisons = []

# ==========================================
# 1. DAO-LEVEL GOVERNANCE LANDSCAPES
# ==========================================

for dao, data in df.groupby("dao"):

    for alpha, group in data.groupby("alpha"):

        finite = group.loc[
            np.isfinite(group.global_log10_k),
            "global_log10_k"
        ]

        changed = group.outcome_changed.dropna()

        summary.append({
            "dao": dao,
            "alpha": alpha,
            "proposals": len(group),
            "mean_gini": group.effective_gini.mean(),
            "median_effective_voters":
                group.effective_voter_count.median(),
            "changed_outcomes": changed.eq(True).sum(),
            "defined_outcomes": len(changed),
            "change_rate":
                changed.eq(True).mean()
                if len(changed) else np.nan,
            "median_log10_k":
                finite.median()
                if len(finite) else np.nan
        })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "dao_comparison.csv",
    index=False
)

# ==========================================
# 2. TEST SQUARE-ROOT OUTCOME VULNERABILITY
# ==========================================

sqrt = df[df.alpha == 0.5].copy()

groups = list(sqrt.groupby("dao"))
groups.append(("Pooled validation sample", sqrt))

for dao, data in groups:

    a = data.loc[
        data.outcome_changed == True,
        "global_log10_k"
    ]

    b = data.loc[
        data.outcome_changed == False,
        "global_log10_k"
    ]

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if len(a) and len(b):

        u, p = mannwhitneyu(
            a, b,
            alternative="two-sided",
            method="asymptotic"
        )

        delta = 2*u/(len(a)*len(b))-1

        comparisons.append({
            "dao": dao,
            "reversed": len(a),
            "unchanged": len(b),
            "median_log10_reversed": a.median(),
            "median_log10_unchanged": b.median(),
            "log10_median_difference":
                b.median()-a.median(),
            "mann_whitney_u": u,
            "exploratory_p": p,
            "cliffs_delta": delta
        })

    else:
        print(
            dao,
            ": insufficient groups for comparison"
        )

comparison = pd.DataFrame(comparisons)

comparison.to_csv(
    OUT / "dao_statistical_comparison.csv",
    index=False
)

# ==========================================
# 3. FIND MEDIAN RESISTANCE MINIMA
# ==========================================

minima = []

for dao, group in summary.groupby("dao"):

    finite = group.dropna(
        subset=["median_log10_k"]
    )

    if finite.empty:
        continue

    row = finite.loc[
        finite.median_log10_k.idxmin()
    ]

    minima.append({
        "dao": dao,
        "minimum_alpha": row.alpha,
        "minimum_log10_k": row.median_log10_k,
        "interior_minimum":
            0 < row.alpha < 0.99
    })

minima = pd.DataFrame(minima)

minima.to_csv(
    OUT / "resistance_minima.csv",
    index=False
)

# ==========================================
# 4. DETECT WINNER TRANSITIONS
# ==========================================

transitions = []

for pid, group in df.groupby("proposal_id"):

    group = group.sort_values("alpha")

    rows = list(group.itertuples())

    for a, b in zip(rows, rows[1:]):

        if a.winner != b.winner:

            transitions.append({
                "dao": a.dao,
                "proposal_id": pid,
                "title": a.title,
                "alpha_lower": a.alpha,
                "alpha_upper": b.alpha,
                "previous_winner": a.winner,
                "new_winner": b.winner
            })

transitions = pd.DataFrame(
    transitions,
    columns=[
        "dao", "proposal_id", "title",
        "alpha_lower", "alpha_upper",
        "previous_winner", "new_winner"
    ]
)

transitions.to_csv(
    OUT / "cross_dao_transitions.csv",
    index=False
)

# ==========================================
# 5. COMPARATIVE FIGURES
# ==========================================

plots = [
    (
        "mean_gini",
        "Mean effective voting-power Gini",
        "cross_dao_concentration.png"
    ),
    (
        "change_rate",
        "Proportion of proposals changing winner",
        "cross_dao_outcome_sensitivity.png"
    ),
    (
        "median_log10_k",
        "Median log10 reversal threshold",
        "cross_dao_resistance.png"
    )
]

for metric, ylabel, filename in plots:

    plt.figure(figsize=(10, 6))

    for dao, group in summary.groupby("dao"):

        if metric == "median_log10_k":
            group = group[group.alpha <= 0.9]

        plt.plot(
            group.alpha,
            group[metric],
            label=dao,
            linewidth=2
        )

    plt.axvline(
        0.5,
        linestyle="--",
        color="gray",
        alpha=0.7
    )

    plt.xlabel("Voting-weight exponent")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=300)
    plt.close()

# ==========================================
# 6. PRINT RESEARCH RESULTS
# ==========================================

print("\nCROSS-DAO RESEARCH RESULTS")
print("=" * 65)

print("\nSQUARE-ROOT COMPARISON\n")

print(
    summary[summary.alpha == 0.5]
    .to_string(index=False)
)

print("\nVULNERABILITY STATISTICS\n")
print(comparison.to_string(index=False))

print("\nRESISTANCE MINIMA\n")
print(minima.to_string(index=False))

print("\nWINNER TRANSITIONS BY DAO\n")

if not transitions.empty:

    counts = (
        transitions.groupby(
            ["dao", "proposal_id"]
        ).size().reset_index(name="transitions")
    )

    print(
        counts.groupby("dao").agg(
            proposals_with_transitions=(
                "proposal_id", "count"
            ),
            total_transitions=(
                "transitions", "sum"
            ),
            multiple_transitions=(
                "transitions",
                lambda x: (x > 1).sum()
            )
        ).to_string()
    )

print("\nPRECISION STATUS\n")
print(df.global_status.value_counts())

print("\nOutputs saved in:", OUT.resolve())

print(
    "\nP-values are exploratory. "
    "Proposals may share voters and governance contexts, "
    "so independence cannot be assumed. "
    "The pooled comparison may also reflect DAO-level "
    "differences."
)

