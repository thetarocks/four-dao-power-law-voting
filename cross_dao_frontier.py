import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(".")
DATA = ROOT / "cross_dao/recovered_ballots"
OUT = ROOT / "cross_dao/governance_frontier"
OUT.mkdir(exist_ok=True)

ALPHAS = np.linspace(0, 1, 101)

manifest = json.loads(
    (ROOT / "cross_dao/cross_dao_manifest.json").read_text()
)

audit = pd.read_csv(DATA / "recovery_audit.csv")
audit = audit.set_index("proposal_id")

results = []


# ==============================================
# 1. MATHEMATICAL FUNCTIONS
# ==============================================

def gini(values):
    x = np.sort(values)
    n = len(x)

    if n == 0 or x.sum() == 0:
        return np.nan

    return float(
        2 * np.dot(np.arange(1, n + 1), x)
        / (n * x.sum())
        - (n + 1) / n
    )


def reversal_threshold(gap, weight, alpha):

    if gap <= 0 or weight <= 0:
        return np.nan, None, "undefined"

    if alpha == 0:
        k = int(round(gap)) + 2
        return math.log10(k), k, "exact_integer"

    if alpha == 1:
        return np.inf, None, "infinite"

    # Calculate in logarithmic space to avoid overflow.
    log_boundary = (
        math.log1p(gap / weight)
        / (1 - alpha)
        / math.log(10)
    )

    # For very large thresholds, report only
    # their approximate order of magnitude.
    if log_boundary > 12:
        return log_boundary, None, "log_approximation"

    boundary = (1 + gap / weight) ** (1 / (1 - alpha))

    # Floating-point values close to an integer
    # require additional precision before publication.
    if abs(boundary - round(boundary)) < 1e-8:
        status = "near_integer_review"
    else:
        status = "finite"

    k = math.floor(boundary) + 1

    return math.log10(k), k, status


# ==============================================
# 2. LOAD AND CHECK EACH PROPOSAL
# ==============================================

for p in manifest:

    pid = p["id"]
    title = p["title"]

    print("\nAnalysing:", title)

    df = pd.read_csv(DATA / f"{pid}.csv")

    df["vp"] = pd.to_numeric(
        df["vp"], errors="coerce"
    )

    df["choice"] = pd.to_numeric(
        df["choice"], errors="coerce"
    )

    assert df["id"].is_unique
    assert df["voter"].str.lower().is_unique
    assert (df["vp"] >= 0).all()
    assert np.isfinite(df["vp"]).all()
    assert df["choice"].between(
        1, len(p["choices"])
    ).all()
    assert (df["choice"] % 1 == 0).all()

    raw_count = len(df)

    df = df[df["vp"] > 0].copy()

    vp = df["vp"].to_numpy(dtype=float)
    choices = df["choice"].to_numpy(dtype=int)

    choice_ids = np.arange(
        1, len(p["choices"]) + 1
    )

    validation_passed = str(
        audit.loc[pid, "validation_passed"]
    ).lower() == "true"

    # Baseline linear voting scores
    baseline = np.array([
        vp[choices == c].sum()
        for c in choice_ids
    ])

    baseline_order = np.argsort(-baseline)

    baseline_tie = np.isclose(
        baseline[baseline_order[0]],
        baseline[baseline_order[1]],
        rtol=1e-12,
        atol=0
    )

    baseline_winner = (
        None if baseline_tie
        else choice_ids[baseline_order[0]]
    )

    # ==========================================
    # 3. ANALYSE ALL 101 VOTING EXPONENTS
    # ==========================================

    for alpha in ALPHAS:

        alpha = float(alpha)

        weights = np.power(vp, alpha)

        scores = np.array([
            weights[choices == c].sum()
            for c in choice_ids
        ])

        order = np.argsort(-scores)

        win_idx = order[0]
        runner_idx = order[1]

        winner = choice_ids[win_idx]
        runner = choice_ids[runner_idx]

        tie = np.isclose(
            scores[win_idx],
            scores[runner_idx],
            rtol=1e-12,
            atol=0
        )

        total = scores.sum()

        gap = scores[win_idx] - scores[runner_idx]

        margin = gap / total * 100

        shares = weights / weights.sum()

        effective_gini = gini(weights)

        hhi = float(np.sum(shares ** 2))

        effective_voters = 1 / hhi

        top10 = float(
            np.sort(shares)[-10:].sum() * 100
        )

        # ======================================
        # 4. RUNNER-UP ATTACKER MODEL
        # ======================================

        runner_weights = weights[
            choices == runner
        ]

        W = (
            float(runner_weights.max())
            if len(runner_weights)
            else 0
        )

        if tie:
            log_k = np.nan
            k = None
            status = "tie"
        else:
            log_k, k, status = reversal_threshold(
                gap, W, alpha
            )

        # ======================================
        # 5. ALL LOSING CHOICES
        # ======================================

        candidates = []

        if not tie:

            for idx, choice in enumerate(choice_ids):

                if choice == winner:
                    continue

                losing_weights = weights[
                    choices == choice
                ]

                if len(losing_weights) == 0:
                    continue

                attacker_weight = float(
                    losing_weights.max()
                )

                losing_gap = (
                    scores[win_idx] - scores[idx]
                )

                lk, exact_k, st = reversal_threshold(
                    losing_gap,
                    attacker_weight,
                    alpha
                )

                candidates.append(
                    (lk, exact_k, int(choice), st)
                )

        if candidates:

            strongest = min(
                candidates,
                key=lambda x: x[0]
            )

            global_log_k = strongest[0]
            global_k = strongest[1]
            strongest_choice = strongest[2]
            global_status = strongest[3]

        else:

            global_log_k = np.nan
            global_k = None
            strongest_choice = None
            global_status = "undefined"

        results.append({

            "proposal_id": pid,
            "dao": p["dao"],
            "title": title,
            "validated": validation_passed,
            "raw_records": raw_count,
            "positive_power_records": len(df),

            "alpha": round(alpha, 2),

            "effective_gini": effective_gini,
            "effective_hhi": hhi,
            "effective_voter_count": effective_voters,
            "top10_share_pct": top10,

            "winner": (
                "TIE" if tie
                else p["choices"][winner - 1]
            ),

            "linear_winner": (
                "TIE" if baseline_tie
                else p["choices"][baseline_winner - 1]
            ),

            "outcome_changed": (
                None if tie or baseline_tie
                else bool(winner != baseline_winner)
            ),

            "winning_margin_pct": margin,
            "gap_G": gap,
            "attacker_W": W,

            "runner_up_log10_k": log_k,
            "runner_up_k": (
                str(k) if k is not None else ""
            ),
            "runner_up_status": status,

            "global_log10_k": global_log_k,
            "global_k": (
                str(global_k)
                if global_k is not None else ""
            ),
            "global_status": global_status,

            "strongest_losing_choice": (
                p["choices"][strongest_choice - 1]
                if strongest_choice is not None
                else ""
            )
        })

    print("Completed 101 voting rules.")


# ==============================================
# 6. EXPORT FULL RESULTS
# ==============================================

res = pd.DataFrame(results)

res.to_csv(
    OUT / "governance_landscape.csv",
    index=False
)

# Use only strictly validated proposals for
# the primary aggregate comparison.

valid = res[res["validated"]].copy()


# ==============================================
# 7. AGGREGATE TRADE-OFF ANALYSIS
# ==============================================

def aggregate(data, label):

    rows = []

    for alpha, group in data.groupby("alpha"):

        finite = group.loc[
            np.isfinite(group["global_log10_k"]),
            "global_log10_k"
        ]

        changed = group["outcome_changed"].dropna()

        rows.append({

            "sample": label,

            "alpha": alpha,

            "proposals": len(group),

            "mean_gini": group[
                "effective_gini"
            ].mean(),

            "median_hhi": group[
                "effective_hhi"
            ].median(),

            "median_effective_voters": group[
                "effective_voter_count"
            ].median(),

            "mean_top10_pct": group[
                "top10_share_pct"
            ].mean(),

            "outcomes_changed": int(
                changed.eq(True).sum()
            ),

            "defined_outcomes": len(changed),

            "outcome_change_rate": (
                changed.eq(True).mean()
                if len(changed) else np.nan
            ),

            "median_log10_threshold": (
                finite.median()
                if len(finite) else np.nan
            ),

            "infinite_thresholds": int(
                np.isposinf(
                    group["global_log10_k"]
                ).sum()
            )
        })

    return pd.DataFrame(rows)


aggregate_valid = aggregate(
    valid, "113 validated proposals"
)

aggregate_all = aggregate(
    res, "All 113 proposals"
)

combined = pd.concat(
    [aggregate_valid, aggregate_all],
    ignore_index=True
)

combined.to_csv(
    OUT / "frontier_summary.csv",
    index=False
)


# ==============================================
# 8. GENERATE FIGURES
# ==============================================

# Figure A: Voting-power concentration

plt.figure(figsize=(9, 6))

plt.plot(
    aggregate_valid["alpha"],
    aggregate_valid["mean_gini"],
    label="113 validated proposals"
)

plt.plot(
    aggregate_all["alpha"],
    aggregate_all["mean_gini"],
    linestyle="--",
    label="All 113 proposals"
)

plt.xlabel("Voting-weight exponent")
plt.ylabel("Mean effective voting-power Gini")
plt.title("Voting-power concentration across voting rules")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "concentration_curve.png", dpi=300)
plt.close()


# Figure B: Outcome sensitivity

plt.figure(figsize=(9, 6))

plt.step(
    aggregate_valid["alpha"],
    aggregate_valid["outcomes_changed"],
    where="mid",
    label="113 validated proposals"
)

plt.step(
    aggregate_all["alpha"],
    aggregate_all["outcomes_changed"],
    where="mid",
    linestyle="--",
    label="All 113 proposals"
)

plt.xlabel("Voting-weight exponent")
plt.ylabel("Proposals with changed winners")
plt.title("Outcome sensitivity across voting rules")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "outcome_sensitivity.png", dpi=300)
plt.close()


# Figure C: Structural resistance

plt.figure(figsize=(9, 6))

plt.plot(
    aggregate_valid["alpha"],
    aggregate_valid["median_log10_threshold"],
    label="113 validated proposals"
)

plt.plot(
    aggregate_all["alpha"],
    aggregate_all["median_log10_threshold"],
    linestyle="--",
    label="All 113 proposals"
)

plt.xlabel("Voting-weight exponent")
plt.ylabel("Median log10 reversal threshold")
plt.title("Structural resistance to identity fragmentation")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "resistance_curve.png", dpi=300)
plt.close()


# Figure D: Proposal-level vulnerability heatmap

heat = res.pivot(
    index="title",
    columns="alpha",
    values="global_log10_k"
)

# Exclude alpha=1, where thresholds are infinite.
heat = heat.loc[:, heat.columns < 1]

values = heat.to_numpy(dtype=float)

finite = values[np.isfinite(values)]

vmax = (
    np.percentile(finite, 95)
    if len(finite) else 1
)

plt.figure(figsize=(14, 9))

plt.imshow(
    np.ma.masked_invalid(values),
    aspect="auto",
    cmap="viridis",
    interpolation="nearest",
    vmin=0,
    vmax=vmax
)

ticks = [0, 25, 50, 75, 99]

plt.xticks(
    ticks,
    [f"{heat.columns[i]:.2f}" for i in ticks]
)

plt.yticks(
    range(len(heat.index)),
    [name[:45] for name in heat.index],
    fontsize=8
)

plt.xlabel("Voting-weight exponent")
plt.colorbar(
    label="log10 minimum identities (upper color scale clipped)"
)

plt.title("Proposal-level governance vulnerability landscape")
plt.tight_layout()
plt.savefig(OUT / "vulnerability_heatmap.png", dpi=300)
plt.close()


# Figure E: Equality-resistance trade-off

plot = aggregate_valid.dropna(
    subset=["median_log10_threshold"]
)

plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    plot["mean_gini"],
    plot["median_log10_threshold"],
    c=plot["alpha"],
    cmap="viridis",
    s=35
)

plt.colorbar(scatter, label="Voting exponent")

plt.xlabel("Mean effective voting-power Gini")
plt.ylabel("Median log10 reversal threshold")

plt.title(
    "Equality versus structural resistance"
)

plt.tight_layout()
plt.savefig(OUT / "governance_tradeoff.png", dpi=300)
plt.close()


# ==============================================
# 9. PRINT KEY RESEARCH RESULTS
# ==============================================

print("\n" + "=" * 65)
print("GENERALIZED GOVERNANCE RESEARCH")
print("=" * 65)

print("Proposals:", res.proposal_id.nunique())
print("Proposal-rule combinations:", len(res))
print("Strictly validated combinations:", len(valid))

selected = combined[
    combined["alpha"].isin(
        [0, 0.25, 0.5, 0.75, 0.9, 0.99, 1]
    )
]

print("\nKEY EXPONENT COMPARISON\n")

print(
    selected[[
        "sample",
        "alpha",
        "mean_gini",
        "median_effective_voters",
        "outcomes_changed",
        "median_log10_threshold",
        "infinite_thresholds"
    ]].to_string(index=False)
)

print("\nSQUARE-ROOT BASELINE CHECK\n")

print(
    res[res["alpha"] == 0.5][[
        "title",
        "validated",
        "runner_up_k",
        "global_k",
        "effective_gini"
    ]].to_string(index=False)
)

print("\nNUMERICAL PRECISION WARNINGS")

print(
    res["global_status"].value_counts()
)

print("\nOutputs saved in:", OUT.resolve())

print(
    "\nThese are structural mathematical diagnostics, "
    "not estimates of real-world attack costs."
)

