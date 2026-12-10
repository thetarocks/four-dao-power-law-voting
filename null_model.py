import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import mannwhitneyu

ROOT = Path("cross_dao")
DATA = ROOT / "recovered_ballots"
OUT = ROOT / "null_model"
OUT.mkdir(exist_ok=True)

SEED = 20261210
N_SIM = 1000

rng = np.random.default_rng(SEED)

manifest = json.loads(
    (ROOT / "cross_dao_manifest.json").read_text()
)

audit = pd.read_csv(
    DATA / "recovery_audit.csv"
).set_index("proposal_id")

datasets = []

# ==========================================
# 1. LOAD VALIDATED DATA
# ==========================================

for p in manifest:

    pid = p["id"]

    passed = str(
        audit.loc[pid, "validation_passed"]
    ).lower() == "true"

    if not passed:
        continue

    df = pd.read_csv(DATA / f"{pid}.csv")

    df = df[df["vp"] > 0].copy()

    vp = df["vp"].to_numpy(dtype=float)
    choices = df["choice"].to_numpy(dtype=int) - 1

    n_choices = len(p["choices"])

    assert np.isfinite(vp).all()
    assert (vp > 0).all()
    assert (choices >= 0).all()
    assert (choices < n_choices).all()

    datasets.append({
        "proposal_id": pid,
        "dao": p["dao"],
        "vp": vp,
        "sqrt_vp": np.sqrt(vp),
        "choices": choices,
        "n_choices": n_choices
    })

assert len(datasets) == 113

print("Validated proposals:", len(datasets))
print("Positive-power ballots:",
      sum(len(d["vp"]) for d in datasets))


# ==========================================
# 2. EVALUATE A VOTING DISTRIBUTION
# ==========================================

def evaluate(d, choices):

    vp = d["vp"]
    weights = d["sqrt_vp"]
    n = d["n_choices"]

    linear = np.bincount(
        choices, weights=vp, minlength=n
    )

    square = np.bincount(
        choices, weights=weights, minlength=n
    )

    linear_order = np.argsort(-linear)
    square_order = np.argsort(-square)

    if np.isclose(
        linear[linear_order[0]],
        linear[linear_order[1]],
        rtol=1e-12, atol=0
    ):
        return None

    if np.isclose(
        square[square_order[0]],
        square[square_order[1]],
        rtol=1e-12, atol=0
    ):
        return None

    linear_winner = linear_order[0]
    winner = square_order[0]

    changed = bool(linear_winner != winner)

    # Largest individual wallet weight per choice.

    maximum = np.zeros(n)

    np.maximum.at(
        maximum, choices, weights
    )

    thresholds = []

    for c in range(n):

        if c == winner or maximum[c] <= 0:
            continue

        gap = square[winner] - square[c]
        ratio = gap / maximum[c]

        boundary = (1 + ratio) ** 2

        k = math.floor(boundary) + 1

        thresholds.append(math.log10(k))

    if not thresholds:
        return None

    return {
        "dao": d["dao"],
        "changed": changed,
        "log10_threshold": min(thresholds)
    }


# ==========================================
# 3. DAO-STRATIFIED EFFECT SIZE
# ==========================================

def stratified_delta(rows):

    numerator = 0
    denominator = 0

    for dao in sorted({r["dao"] for r in rows}):

        a = np.array([
            r["log10_threshold"]
            for r in rows
            if r["dao"] == dao and r["changed"]
        ])

        b = np.array([
            r["log10_threshold"]
            for r in rows
            if r["dao"] == dao and not r["changed"]
        ])

        if len(a) == 0 or len(b) == 0:
            continue

        pairs = len(a) * len(b)

        u = mannwhitneyu(
            a, b,
            alternative="two-sided",
            method="asymptotic"
        ).statistic

        numerator += 2 * u - pairs
        denominator += pairs

    if denominator == 0:
        return np.nan, 0

    return numerator / denominator, denominator


# ==========================================
# 4. RECOMPUTE OBSERVED BENCHMARK
# ==========================================

observed_rows = []

for d in datasets:

    result = evaluate(d, d["choices"])

    if result is not None:
        observed_rows.append(result)

observed, observed_pairs = stratified_delta(
    observed_rows
)

observed_reversals = sum(
    r["changed"] for r in observed_rows
)

print("\nOBSERVED BENCHMARK")
print("Reversals:", observed_reversals)
print("Cliff's delta:", observed)
print("Within-DAO pairs:", observed_pairs)

if not np.isclose(
    observed, -0.8380952380952381, atol=1e-6
):
    raise RuntimeError(
        "Observed benchmark differs from previous analysis. "
        "Investigate before proceeding."
    )


# ==========================================
# 5. RANDOMIZED BALLOT-CHOICE NULL MODEL
# ==========================================

simulations = []

for simulation in range(N_SIM):

    rows = []

    for d in datasets:

        shuffled = rng.permutation(
            d["choices"]
        )

        result = evaluate(d, shuffled)

        if result is not None:
            rows.append(result)

    delta, pairs = stratified_delta(rows)

    reversed_rows = [
        r["log10_threshold"]
        for r in rows if r["changed"]
    ]

    unchanged_rows = [
        r["log10_threshold"]
        for r in rows if not r["changed"]
    ]

    simulations.append({

        "simulation": simulation + 1,

        "defined_proposals": len(rows),

        "reversed_proposals": len(reversed_rows),

        "unchanged_proposals": len(unchanged_rows),

        "stratified_delta": delta,

        "within_dao_pairs": pairs,

        "median_log10_reversed":
            np.median(reversed_rows)
            if reversed_rows else np.nan,

        "median_log10_unchanged":
            np.median(unchanged_rows)
            if unchanged_rows else np.nan
    })

    if (simulation + 1) % 25 == 0:

        pd.DataFrame(simulations).to_csv(
            OUT / "null_simulations.csv",
            index=False
        )

        print(
            f"Completed {simulation+1}/{N_SIM}",
            flush=True
        )


# ==========================================
# 6. COMPARE OBSERVED WITH NULL DISTRIBUTION
# ==========================================

sim = pd.DataFrame(simulations)

sim.to_csv(
    OUT / "null_simulations.csv",
    index=False
)

valid = sim.loc[
    np.isfinite(sim.stratified_delta),
    "stratified_delta"
].to_numpy()

if len(valid) == 0:
    raise RuntimeError("No defined null effects.")

# Directional comparison:
# More negative means stronger association.

p_lower = (
    1 + np.sum(valid <= observed + 1e-12)
) / (len(valid) + 1)

p_upper = (
    1 + np.sum(valid >= observed - 1e-12)
) / (len(valid) + 1)

p_two = min(
    1.0, 2 * min(p_lower, p_upper)
)

summary = pd.DataFrame([{

    "observed_delta": observed,

    "observed_reversals": observed_reversals,

    "simulations": N_SIM,

    "defined_simulations": len(valid),

    "null_mean_delta": valid.mean(),

    "null_median_delta": np.median(valid),

    "null_std_delta": valid.std(ddof=1),

    "null_2_5_percentile":
        np.percentile(valid, 2.5),

    "null_97_5_percentile":
        np.percentile(valid, 97.5),

    "observed_minus_null_mean":
        observed - valid.mean(),

    "lower_tail_p": p_lower,

    "two_sided_tail_p": p_two,

    "mean_null_reversals":
        sim.reversed_proposals.mean(),

    "seed": SEED
}])

summary.to_csv(
    OUT / "null_summary.csv",
    index=False
)

print("\nNULL MODEL RESULTS")
print("=" * 60)

print(summary.T.to_string())


# ==========================================
# 7. PUBLICATION FIGURES
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    valid,
    bins=40,
    edgecolor="white",
    alpha=0.85
)

plt.axvline(
    observed,
    linestyle="--",
    linewidth=2,
    label=f"Observed delta = {observed:.3f}"
)

plt.axvline(
    np.median(valid),
    linestyle=":",
    linewidth=2,
    label="Null median"
)

plt.xlabel("DAO-stratified Cliff's delta")
plt.ylabel("Randomized simulations")
plt.title(
    "Observed association versus randomized ballot choices"
)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "null_effect_distribution.png",
    dpi=300
)

plt.close()


plt.figure(figsize=(10, 6))

plt.hist(
    sim.reversed_proposals,
    bins=25,
    edgecolor="white"
)

plt.axvline(
    observed_reversals,
    linestyle="--",
    linewidth=2,
    label=f"Observed = {observed_reversals}"
)

plt.xlabel("Number of square-root outcome reversals")
plt.ylabel("Randomized simulations")
plt.title("Outcome reversals under randomized voting choices")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "null_reversal_distribution.png",
    dpi=300
)

plt.close()

print("\nOutputs saved in:", OUT.resolve())

print("""
LIMITATIONS

This null model preserves voting powers and choice counts
but assumes that voting choices are exchangeable among
wallets within each proposal.

It does not preserve cross-proposal voting dependence,
delegation structure, ideological preferences, or
strategic coordination.

A difference from the null distribution is not evidence
of causation or proof of a specific behavioural mechanism.
""")

