import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import hashlib
import math
import json

ROOT = Path(".")
OUT = ROOT / "research_extension"
OUT.mkdir(exist_ok=True)

ALPHAS = np.linspace(0, 1, 101)

summary = []
sensitivity = []
manifest = []
rejected = []

# --------------------------------------------------
# 1. Discover ballot-level datasets
# --------------------------------------------------

datasets = []

for path in (ROOT / "recovered_ballots").rglob("*"):
    if not path.is_file():
        continue

    if any(x in path.parts for x in
           [".venv", ".git", "research_extension"]):
        continue

    if path.suffix.lower() not in [".csv", ".json", ".parquet"]:
        continue

    try:
        if path.suffix == ".csv":
            df = pd.read_csv(path)
        elif path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_json(path)

        df.columns = df.columns.astype(str).str.lower()

        if {"vp", "choice"}.issubset(df.columns):
            datasets.append((path, df))
            print(f"Found: {path} ({len(df):,} records)")

    except Exception as e:
        print(f"Skipped {path}: {e}")

if not datasets:
    raise SystemExit(
        "No ballot-level datasets found. "
        "Recover the historical Snapshot records first."
    )

# --------------------------------------------------
# 2. Group ballot data by proposal
# --------------------------------------------------

groups = {}

for path, df in datasets:
    proposal_col = next(
        (c for c in ["proposal_id", "proposal", "proposalid"]
         if c in df.columns), None
    )

    if proposal_col:
        for proposal, group in df.groupby(proposal_col):
            groups.setdefault(str(proposal), []).append((path, group))
    else:
        groups.setdefault(path.stem, []).append((path, df))

# --------------------------------------------------
# 3. Validate and calculate results
# --------------------------------------------------

for proposal, sources in groups.items():

    # Do not blindly merge potentially overlapping datasets.
    if len(sources) != 1:
        rejected.append({
            "proposal": proposal,
            "reason": "Multiple candidate datasets; resolve manually"
        })
        continue

    path, raw = sources[0]
    df = raw.copy()
    original_count = len(df)

    df["vp"] = pd.to_numeric(df["vp"], errors="coerce")

    valid = (
        np.isfinite(df["vp"])
        & (df["vp"] > 0)
        & df["choice"].notna()
    )

    excluded = int((~valid).sum())
    df = df.loc[valid].copy()

    vote_id = next(
        (c for c in ["vote_id", "id"] if c in df.columns),
        None
    )

    duplicate_count = 0

    if vote_id:
        duplicate_count = int(df[vote_id].duplicated().sum())

        if duplicate_count:
            rejected.append({
                "proposal": proposal,
                "reason": "Duplicate vote IDs require investigation"
            })
            continue

    # Wallet-level aggregation is valid only for one
    # eligible ballot per wallet and proposal.

    wallet_col = next(
        (c for c in ["voter", "wallet", "address"]
         if c in df.columns), None
    )

    if wallet_col:
        if df[wallet_col].duplicated().any():
            rejected.append({
                "proposal": proposal,
                "reason": "Repeated wallets require ballot-history validation"
            })
            continue

    if df.empty or df["choice"].nunique() < 2:
        continue

    # Reject complex ballot representations.
    if df["choice"].astype(str).str.contains(
        r"[\[\]\{\}]", regex=True
    ).any():
        rejected.append({
            "proposal": proposal,
            "reason": "Complex ballot choices detected"
        })
        continue

    vp = df["vp"].to_numpy(dtype=float)

    # Gini coefficient
    x = np.sort(vp)
    n = len(x)

    gini = (
        2 * np.dot(np.arange(1, n + 1), x)
        / (n * x.sum())
        - (n + 1) / n
    )

    shares = vp / vp.sum()
    hhi = np.sum(shares ** 2)
    top10 = np.sort(shares)[-10:].sum() * 100

    # Linear and square-root outcomes
    linear = df.groupby("choice")["vp"].sum().sort_values(
        ascending=False
    )

    df["sqrt_weight"] = np.sqrt(df["vp"])

    sqrt_scores = df.groupby("choice")[
        "sqrt_weight"
    ].sum().sort_values(ascending=False)

    linear_winner = linear.index[0]
    sqrt_winner = sqrt_scores.index[0]
    runner_up = sqrt_scores.index[1]

    linear_tie = np.isclose(
        linear.iloc[0], linear.iloc[1], rtol=1e-12, atol=0
    )

    sqrt_tie = np.isclose(
        sqrt_scores.iloc[0], sqrt_scores.iloc[1],
        rtol=1e-12, atol=0
    )

    flipped = (
        None if linear_tie or sqrt_tie
        else bool(linear_winner != sqrt_winner)
    )

    linear_margin = (
        (linear.iloc[0] - linear.iloc[1])
        / linear.sum() * 100
    )

    sqrt_margin = (
        (sqrt_scores.iloc[0] - sqrt_scores.iloc[1])
        / sqrt_scores.sum() * 100
    )

    # --------------------------------------------------
    # 4. Sybil reversal threshold
    # --------------------------------------------------

    G = float(sqrt_scores.iloc[0] - sqrt_scores.iloc[1])

    W = float(
        df.loc[df["choice"] == runner_up, "sqrt_weight"].max()
    )

    r = G / W

    threshold = (
        None if sqrt_tie
        else math.floor((1 + r) ** 2) + 1
    )

    # Generalize across ALL losing choices, not only runner-up.
    candidates = []

    if not sqrt_tie:
        for choice, score in sqrt_scores.items():
            if choice == sqrt_winner:
                continue

            gap = float(sqrt_scores.iloc[0] - score)

            weight = float(
                df.loc[
                    df["choice"] == choice,
                    "sqrt_weight"
                ].max()
            )

            k = math.floor((1 + gap / weight) ** 2) + 1

            candidates.append((k, str(choice)))

    global_threshold, strongest_choice = (
        min(candidates) if candidates else (None, None)
    )

    summary.append({
        "proposal": proposal,
        "records": len(df),
        "gini": gini,
        "hhi": hhi,
        "top10_share_pct": top10,
        "linear_winner": str(linear_winner),
        "sqrt_winner": str(sqrt_winner),
        "sqrt_runner_up": str(runner_up),
        "outcome_flipped": flipped,
        "linear_margin_pct": linear_margin,
        "sqrt_margin_pct": sqrt_margin,
        "gap_G": G,
        "attacker_W": W,
        "ratio_r": r,
        "runner_up_threshold": threshold,
        "global_single_wallet_threshold": global_threshold,
        "strongest_losing_choice": strongest_choice
    })

    # --------------------------------------------------
    # 5. Exponent sensitivity analysis
    # --------------------------------------------------

    for alpha in ALPHAS:

        df["weight"] = np.power(vp, alpha)

        scores = df.groupby("choice")[
            "weight"
        ].sum().sort_values(ascending=False)

        tie = np.isclose(
            scores.iloc[0], scores.iloc[1],
            rtol=1e-12, atol=0
        )

        winner = "TIE" if tie else str(scores.index[0])

        margin = (
            (scores.iloc[0] - scores.iloc[1])
            / scores.sum() * 100
        )

        sensitivity.append({
            "proposal": proposal,
            "alpha": round(float(alpha), 2),
            "winner": winner,
            "winning_margin_pct": margin
        })

    # --------------------------------------------------
    # 6. Reproducibility manifest
    # --------------------------------------------------

    manifest.append({
        "proposal": proposal,
        "source_file": str(path),
        "original_records": original_count,
        "valid_records": len(df),
        "excluded_records": excluded,
        "duplicate_vote_ids": (
            duplicate_count if vote_id else None
        ),
        "wallet_ids_available": bool(wallet_col),
        "total_voting_power": float(vp.sum()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    })

    print(
        f"{proposal}: "
        f"{len(df):,} records | "
        f"flipped={flipped} | "
        f"k*={threshold}"
    )

if not summary:
    pd.DataFrame(rejected).to_csv(
        OUT / "rejected_datasets.csv", index=False
    )
    raise SystemExit("No eligible proposals analysed.")

# --------------------------------------------------
# 7. Export research results
# --------------------------------------------------

results = pd.DataFrame(summary)
sens = pd.DataFrame(sensitivity)

results.to_csv(OUT / "proposal_results.csv", index=False)

sens.to_csv(OUT / "exponent_sensitivity.csv", index=False)

pd.DataFrame(manifest).to_csv(
    OUT / "data_manifest.csv", index=False
)

pd.DataFrame(rejected).to_csv(
    OUT / "rejected_datasets.csv", index=False
)

# Detect grid intervals containing winner transitions.
transitions = []

for proposal, group in sens.groupby("proposal"):
    group = group.sort_values("alpha")
    rows = list(group.itertuples())

    for previous, current in zip(rows, rows[1:]):
        if previous.winner != current.winner:
            transitions.append({
                "proposal": proposal,
                "alpha_lower": previous.alpha,
                "alpha_upper": current.alpha,
                "previous_winner": previous.winner,
                "new_winner": current.winner
            })

pd.DataFrame(transitions).to_csv(
    OUT / "winner_transitions.csv", index=False
)

# --------------------------------------------------
# 8. Generate research figures
# --------------------------------------------------

plot_data = results.dropna(
    subset=["runner_up_threshold"]
)

if not plot_data.empty:

    plt.figure(figsize=(10, 6))

    for flipped, group in plot_data.groupby("outcome_flipped"):
        plt.scatter(
            group["gini"],
            group["runner_up_threshold"],
            label=f"Outcome flipped: {flipped}",
            s=65
        )

    plt.yscale("log")
    plt.xlabel("Gini coefficient")
    plt.ylabel("Minimum reversal identities")
    plt.title("Voting concentration and reversal thresholds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "gini_vs_threshold.png", dpi=300)
    plt.close()

    plt.figure(figsize=(12, 7))

    sorted_results = plot_data.sort_values(
        "runner_up_threshold"
    )

    plt.barh(
        sorted_results["proposal"],
        sorted_results["runner_up_threshold"]
    )

    plt.xscale("log")
    plt.xlabel("Minimum reversal identities (log scale)")
    plt.title("Reversal thresholds across eligible proposals")
    plt.tight_layout()
    plt.savefig(OUT / "all_proposal_thresholds.png", dpi=300)
    plt.close()

plt.figure(figsize=(12, 7))

for proposal, group in sens.groupby("proposal"):
    plt.plot(
        group["alpha"],
        group["winning_margin_pct"],
        label=str(proposal)
    )

plt.xlabel("Voting exponent alpha")
plt.ylabel("Winning margin (%)")
plt.title("Sensitivity to voting-weight transformations")

if results.shape[0] <= 15:
    plt.legend(fontsize=6)

plt.tight_layout()
plt.savefig(OUT / "margin_sensitivity.png", dpi=300)
plt.close()

# --------------------------------------------------
# 9. Print summary
# --------------------------------------------------

print("\nRESEARCH EXTENSION SUMMARY")
print("=" * 45)

print(f"Proposals analysed: {len(results)}")
print(f"Ballot records analysed: {results.records.sum():,}")
print(f"Outcome reversals: {results.outcome_flipped.eq(True).sum()}")
print(f"Mean Gini: {results.gini.mean():.6f}")
print(f"Exponent combinations: {len(sens):,}")
print(f"Detected transition intervals: {len(transitions)}")
print(f"Rejected datasets: {len(rejected)}")

print("\nThreshold comparison:")

print(
    results.groupby("outcome_flipped")[
        "runner_up_threshold"
    ].agg(["count", "min", "median", "max"])
)

print("\nOutputs saved in:", OUT.resolve())

print(
    "\nIMPORTANT: Local file validation does not establish "
    "completeness against historical Snapshot records. "
    "Compare manifests against official proposal metadata "
    "before publication."
)

