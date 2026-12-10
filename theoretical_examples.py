import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path("theoretical_examples")
OUT.mkdir(exist_ok=True)

ALPHAS = np.linspace(0, 0.99, 100)

# Synthetic elections:
# Lists contain the voting powers of individual wallets.

examples = {
    "Constant resistance": (
        [1] * 100,
        [100]
    ),
    "Concentrated minority": (
        [1] * 100,
        [80, 5]
    ),
    "Mixed distributions": (
        [1] * 80 + [20] * 3,
        [100, 10, 5]
    )
}

def evaluate(a, b, alpha):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    aw = a ** alpha
    bw = b ** alpha

    qa = aw.sum()
    qb = bw.sum()

    if np.isclose(qa, qb, rtol=1e-12, atol=0):
        return "TIE", np.nan, np.nan

    if qa > qb:
        winner = "A"
        gap = qa - qb
        w = bw.max()
    else:
        winner = "B"
        gap = qb - qa
        w = aw.max()

    r = gap / w

    log_boundary = (
        math.log1p(r)
        / ((1-alpha)*math.log(10))
    )

    return winner, r, log_boundary


# Search synthetic distributions with a fixed seed.
rng = np.random.default_rng(20261210)

for i in range(10000):

    a = rng.integers(
        1, 100, size=rng.integers(5, 40)
    )

    b = rng.integers(
        1, 100, size=rng.integers(5, 40)
    )

    rows = [
        evaluate(a, b, alpha)
        for alpha in ALPHAS
    ]

    values = np.array([r[2] for r in rows])
    winners = {r[0] for r in rows}

    if not np.isfinite(values).all():
        continue

    # Require a constant winner, so non-monotonicity
    # cannot be attributed simply to a winner transition.
    if len(winners) != 1:
        continue

    minimum = np.argmin(values)

    if (
        10 < minimum < 80
        and values[0] - values[minimum] > 0.05
        and values[-1] - values[minimum] > 0.1
    ):

        examples["Non-monotonic counterexample"] = (
            a.tolist(), b.tolist()
        )

        print("Counterexample found")
        print("Choice A:", a.tolist())
        print("Choice B:", b.tolist())
        print("Minimum exponent:", ALPHAS[minimum])
        break


results = []

for name, (a, b) in examples.items():

    for alpha in ALPHAS:

        winner, r, log_k = evaluate(a, b, alpha)

        results.append({
            "example": name,
            "alpha": alpha,
            "winner": winner,
            "ratio_r": r,
            "log10_continuous_boundary": log_k
        })

df = pd.DataFrame(results)

df.to_csv(
    OUT / "theoretical_results.csv",
    index=False
)

import json

(OUT / "synthetic_elections.json").write_text(
    json.dumps(examples, indent=2)
)

plt.figure(figsize=(10, 6))

for name, group in df.groupby("example"):

    group = group[group.alpha <= 0.9]

    plt.plot(
        group.alpha,
        group.log10_continuous_boundary,
        label=name
    )

plt.xlabel("Voting-weight exponent")
plt.ylabel("log10 continuous reversal boundary")
plt.title("Analytical examples of structural resistance")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT / "theoretical_counterexamples.png",
    dpi=300
)

plt.close()

print("\nSUMMARY")

for name, group in df.groupby("example"):

    valid = group.dropna(
        subset=["log10_continuous_boundary"]
    )

    row = valid.loc[
        valid.log10_continuous_boundary.idxmin()
    ]

    print(
        name,
        "| Minimum alpha:", row.alpha,
        "| Minimum log10 boundary:",
        row.log10_continuous_boundary
    )

print("\nResults saved in:", OUT.resolve())
