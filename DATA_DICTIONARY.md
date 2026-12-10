# Data Dictionary

## Ballot records

id: Snapshot vote identifier.
voter: Public pseudonymous wallet address.
choice: Integer index into proposal choices.
vp: Recorded voting power.
created: Vote creation timestamp.
proposal_id: Snapshot proposal identifier.

## Proposal metadata

votes: Reported ballot count.
scores: Voting-power totals by choice.
scores_total: Aggregate recorded voting power.
type: Ballot type.
start/end: Voting window timestamps.
dao: Governance community.

## Analytical outputs

alpha: Power-law voting exponent.
effective_gini: Gini coefficient after reweighting.
effective_hhi: Herfindahl concentration index.
effective_voter_count: Inverse HHI, not a human count.
outcome_changed: Winner differs from linear weighting.
gap_G: Absolute winning gap.
attacker_W: Attacker's baseline effective voting weight.
runner_up_k: Strict runner-up reversal threshold.
global_k: Minimum threshold across eligible losing choices.
global_log10_k: Base-10 logarithmic threshold representation.
validated: Whether configured data checks passed.

Very large thresholds may be represented logarithmically.
Missing values and infinite thresholds must be interpreted
using the associated calculation-status fields.
