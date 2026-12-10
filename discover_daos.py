import requests
import pandas as pd
import json
import time
import random
from pathlib import Path
from datetime import datetime, timezone

URL = "https://hub.snapshot.org/graphql"

OUT = Path("cross_dao")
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

MIN_VOTES = 100
SAMPLE_SIZE = 30
SEED = 20261210

session = requests.Session()

def graphql(query, variables):

    for attempt in range(6):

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
                time.sleep(60)
                continue

            response.raise_for_status()

            payload = response.json()

            if payload.get("errors"):
                raise ValueError(payload["errors"])

            return payload["data"]

        except requests.RequestException as e:
            print("Retry:", e)
            time.sleep(min(2**attempt, 60))

    raise RuntimeError("Repeated API failure")


SPACE_QUERY = """
query ($id: String!) {
  space(id: $id) {
    id
    name
  }
}
"""

PROPOSAL_QUERY = """
query ($space: String!, $skip: Int!) {
  proposals(
    first: 100,
    skip: $skip,
    where: {
      space: $space,
      state: "closed"
    },
    orderBy: "created",
    orderDirection: desc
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
    space {
      id
      name
    }
  }
}
"""

all_eligible = []
selected = []
audit = []

original = json.loads(
    Path("proposals_manifest.json").read_text()
)

original_ids = {p["id"] for p in original}

for dao, space_id in SPACES.items():

    print("\n" + "=" * 60)
    print("DAO:", dao)
    print("Space:", space_id)

    info = graphql(
        SPACE_QUERY, {"id": space_id}
    )["space"]

    if info is None:
        print("Space not found. Requires review.")
        audit.append({
            "dao": dao,
            "space": space_id,
            "status": "space_not_found"
        })
        continue

    print("Verified API space name:", info["name"])

    proposals = {}
    skip = 0

    while True:

        page = graphql(
            PROPOSAL_QUERY,
            {"space": space_id, "skip": skip}
        )["proposals"]

        if not page:
            break

        for p in page:
            if p["id"] in proposals:
                raise RuntimeError(
                    "Duplicate proposal during pagination."
                )

            proposals[p["id"]] = p

        print(
            f"\rRetrieved {len(proposals):,} proposals",
            end="",
            flush=True
        )

        if len(page) < 100:
            break

        if min(p["created"] for p in page) < START:
            break

        skip += 100

    print()

    eligible = []

    for p in proposals.values():

        if p["id"] in original_ids:
            continue

        if p["type"] not in [
            "basic", "single-choice"
        ]:
            continue

        if not (
            START <= p["start"] < END
            and p["end"] <= END
        ):
            continue

        if p["votes"] < MIN_VOTES:
            continue

        if len(p["choices"]) < 2:
            continue

        if p["scores_total"] <= 0:
            continue

        p["dao"] = dao
        eligible.append(p)

    eligible.sort(key=lambda p: p["id"])

    # Separate seeded sample for each DAO.
    rng = random.Random(f"{SEED}:{space_id}")

    sample = rng.sample(
        eligible,
        min(SAMPLE_SIZE, len(eligible))
    )

    all_eligible.extend(eligible)
    selected.extend(sample)

    audit.append({
        "dao": dao,
        "space": space_id,
        "status": "retrieved",
        "retrieved_proposals": len(proposals),
        "eligible_proposals": len(eligible),
        "selected_proposals": len(sample),
        "expected_ballots": sum(
            p["votes"] for p in sample
        )
    })

    print("Eligible:", len(eligible))
    print("Selected:", len(sample))
    print("Expected ballots:",
          sum(p["votes"] for p in sample))

(OUT / "eligible_proposals.json").write_text(
    json.dumps(all_eligible, indent=2)
)

(OUT / "cross_dao_manifest.json").write_text(
    json.dumps(selected, indent=2)
)

pd.DataFrame(audit).to_csv(
    OUT / "selection_audit.csv",
    index=False
)

protocol = {
    "start_utc": "2023-01-01",
    "end_utc_exclusive": "2026-01-01",
    "minimum_votes": MIN_VOTES,
    "sample_size_per_dao": SAMPLE_SIZE,
    "seed": SEED,
    "eligible_ballot_types": [
        "basic", "single-choice"
    ],
    "original_arbitrum_sample_excluded": True
}

(OUT / "sampling_protocol.json").write_text(
    json.dumps(protocol, indent=2)
)

print("\nFINAL SAMPLE")
print(pd.DataFrame(audit).to_string(index=False))

print("\nSelected proposals:", len(selected))

print("Expected ballot records:",
      sum(p["votes"] for p in selected))

print("\nFiles saved in:", OUT.resolve())

