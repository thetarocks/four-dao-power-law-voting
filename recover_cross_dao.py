import requests
import pandas as pd
import json
import time
import math
import hashlib
from pathlib import Path
from datetime import datetime, timezone

URL = "https://hub.snapshot.org/graphql"

OUT = Path("cross_dao/recovered_ballots")
OUT.mkdir(exist_ok=True)

manifest = json.loads(
    Path("cross_dao/cross_dao_manifest.json").read_text()
)

assert len(manifest) == 113
assert len({p["id"] for p in manifest}) == 113

session = requests.Session()

QUERY = """
query ($proposal: String!, $after: Int!, $skip: Int!) {
  votes(
    first: 1000,
    skip: $skip,
    where: {
      proposal: $proposal,
      created_gt: $after
    },
    orderBy: "created",
    orderDirection: asc
  ) {
    id
    voter
    choice
    vp
    created
  }
}
"""

BOUNDARY_QUERY = """
query ($proposal: String!, $after: Int!, $before: Int!,
       $skip: Int!) {
  votes(
    first: 1000,
    skip: $skip,
    where: {
      proposal: $proposal,
      created_gt: $after,
      created_lt: $before
    },
    orderBy: "id",
    orderDirection: asc
  ) {
    id
    voter
    choice
    vp
    created
  }
}
"""

def request_graphql(query, variables):

    for attempt in range(7):

        time.sleep(1.1)

        try:
            response = session.post(
                URL,
                json={
                    "query": query,
                    "variables": variables
                },
                timeout=60
            )

            if response.status_code == 429:
                wait = float(
                    response.headers.get("Retry-After", 60)
                )
                print(f"Rate limited. Retrying in {wait}s.")
                time.sleep(wait)
                continue

            response.raise_for_status()

            payload = response.json()

            if payload.get("errors"):
                raise ValueError(payload["errors"])

            return payload["data"]["votes"]

        except ValueError:
            raise

        except requests.RequestException as e:
            print(f"Request error: {e}")
            time.sleep(min(2 ** attempt, 60))

    raise RuntimeError("API request failed repeatedly.")


def fetch_votes(proposal):

    records = {}
    cursor = -1

    while True:

        page = request_graphql(
            QUERY,
            {
                "proposal": proposal["id"],
                "after": cursor,
                "skip": 0
            }
        )

        if not page:
            break

        if any(v["created"] <= cursor for v in page):
            raise RuntimeError("Invalid pagination boundary.")

        for vote in page:
            records[vote["id"]] = vote

        last_timestamp = max(
            v["created"] for v in page
        )

        if len(page) < 1000:
            break

        # Recover every vote sharing the final timestamp.
        # Otherwise the next created_gt query can skip votes.

        skip = 0

        while True:

            boundary = request_graphql(
                BOUNDARY_QUERY,
                {
                    "proposal": proposal["id"],
                    "after": last_timestamp - 1,
                    "before": last_timestamp + 1,
                    "skip": skip
                }
            )

            for vote in boundary:

                if vote["created"] != last_timestamp:
                    raise RuntimeError(
                        "Boundary filter returned wrong timestamp."
                    )

                records[vote["id"]] = vote

            if len(boundary) < 1000:
                break

            skip += 1000

        cursor = last_timestamp

        print(
            f"\rRecovered {len(records):,} / "
            f"{proposal['votes']:,} records",
            end="",
            flush=True
        )

    print()

    return list(records.values())


audit = []

for index, proposal in enumerate(manifest, start=1):

    pid = proposal["id"]
    path = OUT / f"{pid}.csv"

    print(
        f"\n[{index}/{len(manifest)}] "
        f"{proposal['title']}"
    )

    if path.exists():

        print("Using existing checkpoint.")
        df = pd.read_csv(path)

    else:

        votes = fetch_votes(proposal)

        if not votes:
            raise RuntimeError("No ballots recovered.")

        df = pd.DataFrame(votes)
        df["proposal_id"] = pid

        # Save atomically to avoid partial checkpoints.
        temp = path.with_suffix(".tmp")
        df.to_csv(temp, index=False)
        temp.replace(path)

    vp = pd.to_numeric(df["vp"], errors="coerce")
    choice = pd.to_numeric(df["choice"], errors="coerce")

    valid_choice = (
        choice.notna()
        & (choice == choice.round())
        & choice.between(1, len(proposal["choices"]))
    )

    invalid_vp = int(
        (~vp.map(math.isfinite) | (vp < 0)).sum()
    )

    invalid_choices = int((~valid_choice).sum())

    duplicate_ids = int(df["id"].duplicated().sum())

    duplicate_wallets = int(
        df["voter"].astype(str).str.lower().duplicated().sum()
    )

    observed_count = len(df)
    expected_count = int(proposal["votes"])

    observed_power = math.fsum(vp.dropna())
    expected_power = float(proposal["scores_total"])

    error_pct = (
        abs(observed_power - expected_power)
        / expected_power * 100
    )

    choice_errors = []

    for j, expected in enumerate(proposal["scores"], 1):

        observed = math.fsum(
            vp[choice == j].dropna()
        )

        choice_errors.append(
            abs(observed - float(expected))
        )

    max_choice_error_pct = (
        max(choice_errors) / expected_power * 100
    )

    passed = (
        observed_count == expected_count
        and duplicate_ids == 0
        and duplicate_wallets == 0
        and invalid_choices == 0
        and invalid_vp == 0
        and error_pct < 0.000001
        and max_choice_error_pct < 0.000001
    )

    row = {
        "proposal_id": pid,
        "title": proposal["title"],
        "dao": proposal["dao"],
        "expected_votes": expected_count,
        "recovered_votes": observed_count,
        "vote_count_difference": (
            observed_count - expected_count
        ),
        "duplicate_vote_ids": duplicate_ids,
        "duplicate_wallets": duplicate_wallets,
        "invalid_choices": invalid_choices,
        "invalid_voting_power": invalid_vp,
        "expected_voting_power": expected_power,
        "recovered_voting_power": observed_power,
        "reconstruction_error_pct": error_pct,
        "max_choice_error_pct_of_total": (
            max_choice_error_pct
        ),
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        "validation_passed": passed
    }

    audit.append(row)

    # Save audit after each proposal.
    pd.DataFrame(audit).to_csv(
        OUT / "recovery_audit.csv",
        index=False
    )

    print(
        f"Expected: {expected_count:,} | "
        f"Recovered: {observed_count:,}"
    )

    print(f"Power error: {error_pct:.10f}%")
    print(f"Validation: {'PASS' if passed else 'REVIEW'}")

report = pd.DataFrame(audit)

print("\nFINAL RECOVERY SUMMARY")
print("=" * 45)

print(f"Proposals: {len(report)}")
print(f"Expected votes: {report.expected_votes.sum():,}")
print(f"Recovered votes: {report.recovered_votes.sum():,}")
print(f"Fully validated: {report.validation_passed.sum()}/{len(manifest)}")

print(
    "Maximum reconstruction error:",
    report.reconstruction_error_pct.max()
)

metadata = {
    "audit_timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "source": URL,
    "manifest_sha256": hashlib.sha256(
        Path("cross_dao/cross_dao_manifest.json").read_bytes()
    ).hexdigest()
}

(OUT / "recovery_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

if not report["validation_passed"].all():

    raise SystemExit(
        "\nSome proposals require investigation. "
        "Review recovery_audit.csv before analysis."
    )

print("\nAll proposals passed the configured checks.")

