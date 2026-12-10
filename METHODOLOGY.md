# Research Methodology

## Discovery sample

Fifteen high-turnout Arbitrum DAO proposals were selected
in the original empirical investigation.

## Validation sample

The validation sample covers closed basic and
single-choice proposals during 2023-2025, with at least
100 recorded ballots and positive aggregate voting power.

A seeded selection of up to 30 proposals per DAO was
drawn from the eligible pool, excluding discovery cases.

Seed: 20261210.

The eligible pool contained 1,155 proposals. Independent
ascending and descending API traversals returned
matching eligible proposal sets.

## Data validation

Recovered vote counts, vote identifiers, wallet identifiers,
choice-level scores, and aggregate voting power were
checked against archived proposal metadata.

The validation sample recovered all 580,174 expected
ballot records across 113 proposals.

Zero-power ballots are excluded from the voting-weight
analysis.

## Mathematical framework

Voting weight is defined as T raised to alpha, where
T is positive recorded voting power and alpha ranges
from zero to one.

Equal partitioning across k identities amplifies an
attacker's effective weight by k raised to (1-alpha).

For alpha below one, a positive winning gap G and
attacker baseline weight W give the strict reversal
threshold:

k* = floor((1 + G/W)^(1/(1-alpha))) + 1

At alpha = 1, fragmentation alone cannot reverse a
positive winning gap under the model.

Both runner-up-specific and all-losing-choice attacker
models are evaluated.

## Statistical methods

The study includes descriptive concentration metrics,
winner-transition detection, within-DAO effect sizes,
stratified permutation testing, bootstrap intervals,
leave-one-DAO-out comparisons and descriptive regression.

Statistical inference is exploratory and does not
establish causal relationships.
