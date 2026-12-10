import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import rankdata, mannwhitneyu
from pathlib import Path

ROOT = Path("cross_dao/governance_frontier")
OUT = ROOT / "final_statistics"
OUT.mkdir(exist_ok=True)

SEED = 20261210
N_PERM = 50000
N_BOOT = 10000

rng = np.random.default_rng(SEED)

# ==========================================
# 1. LOAD VALIDATION SAMPLE
# ==========================================

landscape = pd.read_csv(
    ROOT / "governance_landscape.csv"
)

df = landscape[
    (landscape.alpha == 0.5)
    & (landscape.validated == True)
].copy()

assert df.proposal_id.is_unique
assert len(df) == 113

baseline = landscape[
    landscape.alpha == 1
][[
    "proposal_id",
    "effective_gini"
]].rename(columns={
    "effective_gini": "linear_gini"
})

df = df.merge(
    baseline,
    on="proposal_id",
    validate="one_to_one"
)

df = df[
    np.isfinite(df.global_log10_k)
    & df.outcome_changed.notna()
].copy()

df["reversed"] = (
    df.outcome_changed == True
).astype(int)

df["log_turnout"] = np.log10(
    df.positive_power_records
)

print("Eligible proposals:", len(df))
print("Reversed:", df.reversed.sum())
print("Unchanged:", (df.reversed == 0).sum())

df.to_csv(
    OUT / "statistical_sample.csv",
    index=False
)

# ==========================================
# 2. WITHIN-DAO EFFECT SIZES
# ==========================================

def effect(a, b):

    if len(a) == 0 or len(b) == 0:
        return np.nan

    differences = (
        np.asarray(a)[:, None]
        - np.asarray(b)[None, :]
    )

    return np.sign(differences).mean()


groups = []
individual = []

for dao, data in df.groupby("dao"):

    a = data.loc[
        data.reversed == 1,
        "global_log10_k"
    ].to_numpy()

    b = data.loc[
        data.reversed == 0,
        "global_log10_k"
    ].to_numpy()

    row = {
        "dao": dao,
        "reversed": len(a),
        "unchanged": len(b),
        "median_log10_reversed":
            np.median(a) if len(a) else np.nan,
        "median_log10_unchanged":
            np.median(b) if len(b) else np.nan
    }

    if len(a) and len(b):

        u, p = mannwhitneyu(
            a, b,
            alternative="two-sided",
            method="asymptotic"
        )

        delta = effect(a, b)

        row.update({
            "cliffs_delta": delta,
            "within_dao_pairs": len(a)*len(b),
            "exploratory_p": p
        })

        groups.append((dao, a, b))

    individual.append(row)

individual = pd.DataFrame(individual)

individual.to_csv(
    OUT / "within_dao_effects.csv",
    index=False
)

# ==========================================
# 3. STRATIFIED EFFECT SIZE
# ==========================================

def stratified_effect(groups):

    numerator = 0
    denominator = 0

    for dao, a, b in groups:

        pairs = len(a)*len(b)

        numerator += effect(a, b)*pairs
        denominator += pairs

    return (
        numerator/denominator
        if denominator else np.nan
    )


observed = stratified_effect(groups)

print("\nWITHIN-DAO EFFECTS")
print(individual.to_string(index=False))

print("\nSTRATIFIED CLIFF'S DELTA")
print(observed)

# ==========================================
# 4. STRATIFIED PERMUTATION TEST
# ==========================================

# Preserve the number of reversed and unchanged
# proposals separately within each DAO.

perm_numerator = np.zeros(N_PERM)
pair_total = 0

for dao, a, b in groups:

    values = np.concatenate([a, b])
    ranks = rankdata(values)

    n1 = len(a)
    n2 = len(b)
    pairs = n1*n2

    # Generate random group assignments,
    # preserving the observed group sizes.

    random_keys = rng.random(
        (N_PERM, len(values))
    )

    selected = np.argpartition(
        random_keys,
        n1-1,
        axis=1
    )[:, :n1]

    rank_sums = ranks[selected].sum(axis=1)

    u = rank_sums - n1*(n1+1)/2

    perm_numerator += 2*u-pairs
    pair_total += pairs

permuted = perm_numerator/pair_total

p_perm = (
    1 + np.sum(
        np.abs(permuted)
        >= abs(observed)-1e-12
    )
)/(N_PERM+1)

print("\nSTRATIFIED PERMUTATION TEST")
print("Permutations:", N_PERM)
print("Comparable within-DAO pairs:", pair_total)
print("Observed delta:", observed)
print("Exploratory p-value:", p_perm)

# ==========================================
# 5. STRATIFIED BOOTSTRAP
# ==========================================

bootstrap = []

for _ in range(N_BOOT):

    sampled = []

    for dao, a, b in groups:

        aa = rng.choice(
            a, size=len(a), replace=True
        )

        bb = rng.choice(
            b, size=len(b), replace=True
        )

        sampled.append((dao, aa, bb))

    bootstrap.append(
        stratified_effect(sampled)
    )

bootstrap = np.asarray(bootstrap)

ci_low, ci_high = np.percentile(
    bootstrap, [2.5, 97.5]
)

print("\nBOOTSTRAP INTERVAL")
print("Lower:", ci_low)
print("Upper:", ci_high)

# ==========================================
# 6. LEAVE-ONE-DAO-OUT CHECK
# ==========================================

robustness = []

for excluded in df.dao.unique():

    remaining = [
        g for g in groups
        if g[0] != excluded
    ]

    robustness.append({
        "excluded_dao": excluded,
        "remaining_comparable_daos":
            len(remaining),
        "stratified_delta":
            stratified_effect(remaining)
    })

robustness = pd.DataFrame(robustness)

robustness.to_csv(
    OUT / "leave_one_dao_out.csv",
    index=False
)

print("\nLEAVE-ONE-DAO-OUT CHECK")
print(robustness.to_string(index=False))

# ==========================================
# 7. COVARIATE SENSITIVITY
# ==========================================

# Descriptive regression, NOT a causal model.
#
# Outcome: log10 minimum reversal threshold
# Predictor: square-root outcome reversal
# Controls: DAO, turnout, baseline Gini

dao_dummies = pd.get_dummies(
    df.dao,
    drop_first=True,
    dtype=float
).to_numpy()

y = df.global_log10_k.to_numpy()

turnout = df.log_turnout.to_numpy()
gini = df.linear_gini.to_numpy()

turnout = (
    turnout-turnout.mean()
)/turnout.std()

gini = (
    gini-gini.mean()
)/gini.std()

models = {
    "Unadjusted": np.column_stack([
        np.ones(len(df)),
        df.reversed
    ]),

    "DAO fixed effects": np.column_stack([
        np.ones(len(df)),
        df.reversed,
        dao_dummies
    ]),

    "DAO + turnout + baseline Gini":
        np.column_stack([
            np.ones(len(df)),
            df.reversed,
            dao_dummies,
            turnout,
            gini
        ])
}

regression = []

for name, X in models.items():

    coefficients, _, rank, _ = (
        np.linalg.lstsq(X, y, rcond=None)
    )

    if rank < X.shape[1]:
        raise RuntimeError(
            f"Rank-deficient model: {name}"
        )

    beta = coefficients[1]

    regression.append({
        "model": name,
        "reversal_coefficient_log10": beta,
        "threshold_multiplier": 10**beta
    })

regression = pd.DataFrame(regression)

regression.to_csv(
    OUT / "covariate_sensitivity.csv",
    index=False
)

print("\nDESCRIPTIVE COVARIATE SENSITIVITY")
print(regression.to_string(index=False))

# ==========================================
# 8. SAVE STATISTICAL SUMMARY
# ==========================================

summary = pd.DataFrame([{
    "proposals": len(df),
    "informative_daos": len(groups),
    "within_dao_pairs": pair_total,
    "stratified_cliffs_delta": observed,
    "permutation_p": p_perm,
    "permutations": N_PERM,
    "bootstrap_samples": N_BOOT,
    "bootstrap_lower": ci_low,
    "bootstrap_upper": ci_high,
    "random_seed": SEED
}])

summary.to_csv(
    OUT / "stratified_test.csv",
    index=False
)

# ==========================================
# 9. PUBLICATION FIGURES
# ==========================================

plt.figure(figsize=(9, 5))

plt.hist(
    permuted,
    bins=60,
    edgecolor="white"
)

plt.axvline(
    observed,
    linestyle="--",
    linewidth=2,
    label=f"Observed delta = {observed:.3f}"
)

plt.xlabel("Stratified Cliff's delta")
plt.ylabel("Permutation frequency")
plt.title("DAO-stratified permutation test")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "stratified_permutation.png",
    dpi=300
)

plt.close()

# Proposal-level distributions by community.

plt.figure(figsize=(10, 6))

for i, (dao, a, b) in enumerate(groups):

    plt.scatter(
        i-0.13+rng.uniform(-0.07, 0.07, len(a)),
        a,
        alpha=0.8,
        label="Reversed" if i == 0 else None,
        marker="o"
    )

    plt.scatter(
        i+0.13+rng.uniform(-0.07, 0.07, len(b)),
        b,
        alpha=0.8,
        label="Unchanged" if i == 0 else None,
        marker="x"
    )

plt.xticks(
    range(len(groups)),
    [g[0] for g in groups]
)

plt.ylabel("log10 minimum reversal threshold")
plt.title("Within-DAO structural resistance")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "within_dao_resistance.png",
    dpi=300
)

plt.close()

print("\nFINAL STATISTICAL SUMMARY")
print(summary.to_string(index=False))

print("\nResults saved in:", OUT.resolve())

print("""
INTERPRETATION LIMITATIONS

1. Permutations assume exchangeability within DAOs.
2. Proposals can share voters and governance contexts.
3. Bootstrap intervals assume independent proposals
   within each DAO and outcome group.
4. Small reversed groups limit uncertainty estimates.
5. DAOs without reversals cannot contribute to
   within-DAO group comparisons.
6. Outcome reversal and reversal thresholds depend
   on related mathematical properties of the same
   voting distributions.
7. Associations do not establish causal effects.
""")

