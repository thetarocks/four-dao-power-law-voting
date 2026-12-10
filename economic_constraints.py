import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("cross_dao")
DATA = ROOT / "recovered_ballots"
OUT = ROOT / "economic_constraints"
OUT.mkdir(exist_ok=True)

ALPHAS = [0, 0.25, 0.5, 0.75, 0.9]

# Hypothetical scenario parameters.
# These are NOT empirically measured costs.

COSTS = [1, 5, 10, 50, 100]
BUDGETS = [10, 100, 1000, 10000, 100000]

# Minimum power per identity as a fraction
# of the original attacker's voting power.

MIN_FRACTIONS = [
    0, 0.000001, 0.0001, 0.001, 0.01, 0.1
]

manifest = json.loads(
    (ROOT / "cross_dao_manifest.json").read_text()
)

audit = pd.read_csv(
    DATA / "recovery_audit.csv"
).set_index("proposal_id")

candidates = []

# ==========================================
# 1. COMPUTE ATTACKER THRESHOLDS
# ==========================================

for p in manifest:

    pid = p["id"]

    passed = str(
        audit.loc[pid, "validation_passed"]
    ).lower() == "true"

    if not passed:
        continue

    df = pd.read_csv(DATA / f"{pid}.csv")
    df = df[df.vp > 0].copy()

    vp = df.vp.to_numpy(dtype=float)
    choices = df.choice.to_numpy(dtype=int) - 1

    n_choices = len(p["choices"])

    for alpha in ALPHAS:

        weights = vp ** alpha

        scores = np.bincount(
            choices,
            weights=weights,
            minlength=n_choices
        )

        order = np.argsort(-scores)

        if np.isclose(
            scores[order[0]],
            scores[order[1]],
            rtol=1e-12,
            atol=0
        ):
            continue

        winner = order[0]

        for choice in range(n_choices):

            if choice == winner:
                continue

            mask = choices == choice

            if not mask.any():
                continue

            T = float(vp[mask].max())
            W = T ** alpha

            gap = float(
                scores[winner] - scores[choice]
            )

            if gap <= 0 or W <= 0:
                continue

            log_boundary = (
                math.log1p(gap / W)
                / (1-alpha)
                / math.log(10)
            )

            if alpha == 0:

                k = int(round(gap)) + 2

            elif log_boundary <= 12:

                boundary = (
                    1 + gap/W
                ) ** (1/(1-alpha))

                k = math.floor(boundary) + 1

            else:
                k = None

            candidates.append({
                "proposal_id": pid,
                "dao": p["dao"],
                "alpha": alpha,
                "winner": p["choices"][winner],
                "attacker_choice": p["choices"][choice],
                "attacker_power": T,
                "gap": gap,
                "attacker_weight": W,
                "log10_boundary": log_boundary,
                "threshold": str(k) if k else ""
            })

    print("Completed:", p["title"][:55])

attacks = pd.DataFrame(candidates)

attacks.to_csv(
    OUT / "attacker_candidates.csv",
    index=False
)

# ==========================================
# 2. TEST CONSTRAINED SCENARIOS
# ==========================================

results = []

for row in attacks.itertuples():

    for cost in COSTS:

        for budget in BUDGETS:

            budget_limit = (
                1 + math.floor(budget / cost)
            )

            for fraction in MIN_FRACTIONS:

                power_limit = (
                    math.inf if fraction == 0
                    else math.floor(1 / fraction + 1e-9)
                )

                max_identities = min(
                    budget_limit,
                    power_limit
                )

                # Test the strict reversal inequality
                # directly, avoiding enormous integers.

                additional_weight = (
                    row.attacker_weight
                    * math.expm1(
                        (1-row.alpha)
                        * math.log(max_identities)
                    )
                )

                tolerance = (
                    1e-12 *
                    max(
                        1,
                        abs(row.gap),
                        abs(additional_weight)
                    )
                )

                difference = (
                    additional_weight - row.gap
                )

                feasible = (
                    difference > tolerance
                )

                borderline = (
                    abs(difference) <= tolerance
                )

                results.append({

                    "proposal_id": row.proposal_id,
                    "dao": row.dao,
                    "alpha": row.alpha,

                    "identity_cost": cost,
                    "budget": budget,

                    "minimum_power_fraction":
                        fraction,

                    "maximum_identities":
                        max_identities,

                    "feasible": feasible,
                    "borderline": borderline
                })

scenarios = pd.DataFrame(results)

# A proposal is feasible under a scenario if
# any individual losing-side wallet can
# reverse its outcome within the model.

keys = [
    "proposal_id",
    "dao",
    "alpha",
    "identity_cost",
    "budget",
    "minimum_power_fraction"
]

proposal_results = (
    scenarios.groupby(keys)
    .agg(
        feasible=("feasible", "max"),
        borderline=("borderline", "max")
    )
    .reset_index()
)

proposal_results["borderline"] &= (
    ~proposal_results["feasible"]
)

proposal_results.to_csv(
    OUT / "proposal_scenarios.csv",
    index=False
)

# ==========================================
# 3. AGGREGATE ACROSS PROPOSALS
# ==========================================

scenario_keys = [
    "alpha",
    "identity_cost",
    "budget",
    "minimum_power_fraction"
]

def summarize(data, label):

    summary = (
        data.groupby(scenario_keys)
        .agg(
            evaluated_proposals=(
                "proposal_id", "count"
            ),
            feasible_proposals=(
                "feasible", "sum"
            ),
            feasible_fraction=(
                "feasible", "mean"
            ),
            borderline_proposals=(
                "borderline", "sum"
            )
        )
        .reset_index()
    )

    summary["sample"] = label

    return summary

summaries = [
    summarize(proposal_results, "All DAOs")
]

for dao, group in proposal_results.groupby("dao"):
    summaries.append(summarize(group, dao))

summary = pd.concat(
    summaries, ignore_index=True
)

summary.to_csv(
    OUT / "economic_sensitivity_summary.csv",
    index=False
)

# ==========================================
# 4. BUDGET SENSITIVITY FIGURE
# ==========================================

plot = summary[
    (summary["sample"] == "All DAOs")
    & (summary.identity_cost == 10)
    & (summary.minimum_power_fraction == 0)
]

plt.figure(figsize=(10, 6))

for alpha, group in plot.groupby("alpha"):

    group = group.sort_values("budget")

    plt.plot(
        group.budget,
        100 * group.feasible_fraction,
        marker="o",
        label=f"alpha = {alpha}"
    )

plt.xscale("log")
plt.xlabel("Hypothetical identity budget")
plt.ylabel("Conditionally reversible proposals (%)")
plt.title("Sensitivity to assumed identity budget")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "budget_sensitivity.png",
    dpi=300
)

plt.close()

# ==========================================
# 5. CONSTRAINT HEATMAP
# ==========================================

plot = summary[
    (summary["sample"] == "All DAOs")
    & (summary.alpha == 0.5)
    & (summary.identity_cost == 10)
]

heat = plot.pivot(
    index="minimum_power_fraction",
    columns="budget",
    values="feasible_fraction"
)

plt.figure(figsize=(10, 6))

plt.imshow(
    100 * heat.to_numpy(),
    aspect="auto",
    cmap="viridis",
    vmin=0,
    vmax=100
)

plt.xticks(
    range(len(heat.columns)),
    [str(x) for x in heat.columns]
)

plt.yticks(
    range(len(heat.index)),
    [f"{100*x:g}%" for x in heat.index]
)

plt.xlabel("Hypothetical budget")
plt.ylabel("Minimum fraction of attacker power per identity")

plt.colorbar(
    label="Conditionally reversible proposals (%)"
)

plt.title(
    "Square-root voting: joint constraint sensitivity"
)

plt.tight_layout()

plt.savefig(
    OUT / "economic_constraint_heatmap.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. DAO COMPARISON
# ==========================================

plot = summary[
    (summary["sample"] != "All DAOs")
    & (summary.alpha == 0.5)
    & (summary.identity_cost == 10)
    & (summary.minimum_power_fraction == 0)
]

plt.figure(figsize=(10, 6))

for dao, group in plot.groupby("sample"):

    group = group.sort_values("budget")

    plt.plot(
        group.budget,
        100 * group.feasible_fraction,
        marker="o",
        label=dao
    )

plt.xscale("log")
plt.xlabel("Hypothetical budget")
plt.ylabel("Conditionally reversible proposals (%)")
plt.title("Cross-DAO constrained vulnerability")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "cross_dao_economic_sensitivity.png",
    dpi=300
)

plt.close()

# ==========================================
# 7. PRINT KEY RESULTS
# ==========================================

print("\nECONOMIC CONSTRAINT SENSITIVITY")
print("=" * 65)

print("Proposals:", attacks.proposal_id.nunique())
print("Attacker candidates:", len(attacks))
print("Proposal-scenario evaluations:",
      len(proposal_results))

print("\nSQUARE-ROOT VOTING")
print("Assumed identity cost: 10")
print("No minimum-power constraint\n")

selected = summary[
    (summary["sample"] == "All DAOs")
    & (summary.alpha == 0.5)
    & (summary.identity_cost == 10)
    & (summary.minimum_power_fraction == 0)
]

print(
    selected[[
        "budget",
        "evaluated_proposals",
        "feasible_proposals",
        "feasible_fraction",
        "borderline_proposals"
    ]].to_string(index=False)
)

print("\nCOMPARISON ACROSS EXPONENTS")
print("Budget: 1000")
print("Identity cost: 10\n")

selected = summary[
    (summary["sample"] == "All DAOs")
    & (summary.budget == 1000)
    & (summary.identity_cost == 10)
    & (summary.minimum_power_fraction == 0)
]

print(
    selected[[
        "alpha",
        "evaluated_proposals",
        "feasible_proposals",
        "feasible_fraction",
        "borderline_proposals"
    ]].to_string(index=False)
)

print("\nOutputs saved in:", OUT.resolve())

print("""
IMPORTANT LIMITATIONS

All identity costs and budgets are hypothetical.

Minimum-power fractions are normalized relative
to each candidate's original voting power.

These results assume divisible voting power,
independently eligible identities and fixed
opposing ballots.

Conditional feasibility is not evidence of
real-world economic or operational feasibility.

No actual attacks were performed or attempted.
""")

