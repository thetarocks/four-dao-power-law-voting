# Power-Law Voting in Decentralized Governance

Author: Sharvina Srivastava
Affiliation: CHIREC International School, Hyderabad, India
ORCID: 0009-0009-5869-2197

## Overview

This research investigates voting-power concentration,
counterfactual outcome sensitivity, and structural
resistance to identity fragmentation in decentralized
autonomous organizations.

## Research scope

- 128 governance proposals
- 1,446,498 recovered ballot records
- Four DAO communities: Arbitrum, Aave, Uniswap, ENS
- 101 voting-weight exponents
- 12,928 proposal-rule evaluations
- 127 of 128 proposals passed configured validation checks
- 1,155 eligible proposals in the audited validation pool

The original 15 Arbitrum proposals form a discovery
sample. The additional 113 proposals form a separate
validation sample.

## Reproduce the analysis

Create a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements_frozen.txt

Verify the archived files:

    shasum -a 256 -c SHA256SUMS.txt

This public package excludes raw wallet-level ballot data. The archived
results and figures can be inspected offline, but analyses that depend on
ballots cannot be reproduced from this package alone. To attempt recovery,
run `python recover_ballots.py` and `python recover_cross_dao.py` from the
package root in a separate working copy. These scripts query the live Snapshot
API and write ballot files locally. Availability, API behavior, historical
records, and results may change; recovered data are not guaranteed to match
the original data or reproduce the archived results. Review the recovery
scripts and validation reports before relying on newly recovered data.

For privacy and rights minimization, this package also excludes
`cross_dao/economic_constraints/attacker_candidates.csv`,
`cross_dao/eligible_proposals.json`, and
`cross_dao/sampling_audit/independent_pool.json`. Aggregate economic results,
sampling summaries, selected proposal manifests, and figures remain.
Sampling audits requiring the omitted pool need it to be regenerated from
live sources, which may differ from the original. Running
`economic_constraints.py` regenerates the individual-derived candidate
table in the working copy; review it before sharing. Selected proposal titles,
choices, and other source metadata remain, and their redistribution rights
require review. Derived statistics may still permit re-identification.

After obtaining suitable ballot data, the analytical scripts include:

    python extend_research.py
    python governance_frontier.py
    python cross_dao_frontier.py
    python compare_daos.py
    python final_statistics.py

Run these in a separate extracted working copy.
The scripts regenerate analytical outputs.

Recovery and sampling scripts query the live Snapshot API. Run all scripts
in a separate working copy: they may overwrite archived outputs. Check
`VERSION_2.md` for additional experiments and their limitations.

## Rights and limitations

The MIT license in `LICENSE` applies only to the author's original software.
It does not grant rights in third-party data, dependencies, or other material;
their respective rights and licenses apply. Verify redistribution rights before
sharing any recovered data. The null-model association does not exceed the
randomized benchmark; economic costs are hypothetical and 15 scenarios are
numerically borderline. See the limitations documents for the model's
assumptions, data validation caveats, and lack of independent replication.

See METHODOLOGY.md, DATA_DICTIONARY.md, and LIMITATIONS.md.


## Extended ballot-shuffle experiment

After recovering the validation ballots, run `python null_model.py` from the repository root. The default is 10,000 simulations with NumPy seed 20261210. The script sums pairwise signs directly to compute stratified Cliff's delta.

[Simulation rows](cross_dao/null_model_10000/null_simulations.csv) and [summary](cross_dao/null_model_10000/null_summary.csv) are available without raw ballots. Of 10,000 shuffles, 9,934 had comparable pairs. The remaining 66 have blank deltas and are excluded from the two-sided test (p = 0.22345). The mean reversal count uses all runs.

The original [1,000-run archive](cross_dao/null_model/) remains separate. Its rows match the first 1,000 extended runs to within 1e-12.

## Paper

The `paper/` directory contains the SSRN LaTeX source, compiled PDF, and manuscript figures. The paper reports the archived four-DAO validation results and describes the unresolved recovery and data-rights limitations.

## Repository visibility

This repository is publicly accessible. Raw wallet-level ballots are not included; `.gitignore` blocks common ballot-file paths from future additions. Selected proposal titles, source metadata, and derived results remain. Their redistribution rights have not been independently established; public availability of source records does not by itself establish unrestricted redistribution rights. The MIT license in `LICENSE` applies only to original software; no new license over third-party data is asserted.
