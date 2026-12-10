import requests
import pandas as pd
import json
import time
import hashlib

from pathlib import Path
from datetime import datetime, timezone

URL = "https://hub.snapshot.org/graphql"

ROOT = Path("cross_dao")
OUT = ROOT / "sampling_audit"
OUT.mkdir(exist_ok=True)

SPACES = {
    "Arbitrum": "arbitrumfoundation.eth",
    "Uniswap": "uniswapgovernance.eth",
    "Aave": "aavedao.eth",
    "ENS": "ens.eth"
}

START = int(datetime(
    2023, 1, 1, tzinfo=timezone.utc
).timestamp())

END = int(datetime(
    2026, 1, 1, tzinfo=timezone.utc
).timestamp())

original = json.loads(
    Path("proposals_manifest.json").read_text()
)

original_ids = {p["id"] for p in original}

previous_pool = json.loads(
    (ROOT / "eligible_proposals.json").read_text()
)

selected = json.loads(
    (ROOT / "cross_dao_manifest.json").read_text()
)

session = requests.Session()

QUERY = """
query ($space: String!, $skip: Int!) {
  proposals(
    first: 100,
    skip: $skip,
    where: {
      space: $space,
      state: "closed"
    },
    orderBy: "created",
    orderDirection: asc
  ) {
    id
    title
    type
    votes
    choices
    scores
    scores_total
    start
    end
    created
    snapshot
  }
}
"""

def graphql(variables):

    for attempt in range(7):

        time.sleep(1.1)

        try:
            response = session.post(
                URL,
                json={
                    "query": QUERY,
                    "variables": variables
                },
                timeout=60
            )

            if response.status_code == 429:
                time.sleep(60)
                continue

            response.raise_for_status()

            payload = response.json()

            if payload.get("errors"):
                raise RuntimeError(payload["errors"])

            return payload["data"]["proposals"]

        except requests.RequestException as e:
            print("Retry:", e)
            time.sleep(min(2**attempt, 60))

    raise RuntimeError("API request failed")


def eligible(p):

    return (
        p["id"] not in original_ids
        and p["type"] in ["basic", "single-choice"]
        and START <= p["start"] < END
        and p["end"] <= END
        and p["votes"] >= 100
        and len(p["choices"]) >= 2
        and p["scores_total"] > 0
    )


audit = []
differences = []
verified_pool = []

for dao, space in SPACES.items():

    print("\nAuditing:", dao)

    proposals = {}
    skip = 0

    while True:

        page = graphql({
            "space": space,
            "skip": skip
        })

        if not page:
            break

        for p in page:

            if p["id"] in proposals:
                raise RuntimeError(
                    f"Duplicate proposal in {dao}"
                )

            proposals[p["id"]] = p

        skip += len(page)

        print(
            f"\rRetrieved {len(proposals):,}",
            end="",
            flush=True
        )

        if len(page) < 100:
            break

    print()

    current = {
        p["id"]: p
        for p in proposals.values()
        if eligible(p)
    }

    old = {
        p["id"]: p
        for p in previous_pool
        if p["dao"] == dao
    }

    chosen = {
        p["id"]: p
        for p in selected
        if p["dao"] == dao
    }

    added = set(current) - set(old)
    missing = set(old) - set(current)

    selection_missing = (
        set(chosen) - set(current)
    )

    metadata_changed = 0

    for pid in set(old) & set(current):

        fields = [
            "votes",
            "scores_total",
            "scores",
            "start",
            "end",
            "type",
            "choices"
        ]

        changed = [
            key for key in fields
            if old[pid].get(key)
            != current[pid].get(key)
        ]

        if changed:

            metadata_changed += 1

            differences.append({
                "dao": dao,
                "proposal_id": pid,
                "difference": "metadata_changed",
                "fields": ",".join(changed)
            })

    for pid in sorted(added):

        differences.append({
            "dao": dao,
            "proposal_id": pid,
            "difference": "newly_found"
        })

    for pid in sorted(missing):

        differences.append({
            "dao": dao,
            "proposal_id": pid,
            "difference": "previously_present"
        })

    for p in current.values():
        p["dao"] = dao
        verified_pool.append(p)

    audit.append({

        "dao": dao,

        "previous_eligible": len(old),

        "recovered_eligible": len(current),

        "newly_found": len(added),

        "previously_present_only": len(missing),

        "metadata_changed": metadata_changed,

        "selected_proposals": len(chosen),

        "selected_missing": len(selection_missing),

        "pool_matches": not added and not missing
    })


report = pd.DataFrame(audit)

report.to_csv(
    OUT / "sampling_completeness.csv",
    index=False
)

pd.DataFrame(
    differences,
    columns=[
        "dao",
        "proposal_id",
        "difference",
        "fields"
    ]
).to_csv(
    OUT / "sampling_differences.csv",
    index=False
)

(OUT / "independent_pool.json").write_text(
    json.dumps(verified_pool, indent=2)
)

print("\nSAMPLING COMPLETENESS AUDIT")
print("=" * 70)
print(report.to_string(index=False))

print("\nAll sampling pools match:",
      report.pool_matches.all())

print("All selected proposals recovered:",
      report.selected_missing.sum() == 0)

print("\nORIGINAL MANIFEST CHECKSUMS")

for name in [
    "eligible_proposals.json",
    "cross_dao_manifest.json",
    "sampling_protocol.json"
]:

    path = ROOT / name

    print(
        name,
        hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    )

print("\nAudit saved in:", OUT.resolve())

