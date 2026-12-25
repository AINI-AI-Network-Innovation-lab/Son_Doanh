"""Registry of all 8 server-side seed policies (each defined in ``common/policies/``)."""

from common.BaseSeedPolicy import BaseSeedPolicy
from common.policies import (
    BurstDriftPolicy,
    DecayingRandomPolicy,
    EveryRoundPolicy,
    FixedSeedPolicy,
    MilestonePolicy,
    PeriodicPolicy,
    RandomIntervalPolicy,
    RandomPolicy,
)

SEED_POLICIES: dict[str, type[BaseSeedPolicy]] = {
    "random": RandomPolicy,
    "period": PeriodicPolicy,
    "fixed": FixedSeedPolicy,
    "every_round": EveryRoundPolicy,
    "milestone": MilestonePolicy,
    "random_interval": RandomIntervalPolicy,
    "burst": BurstDriftPolicy,
    "decay_random": DecayingRandomPolicy,
}

POLICIES = SEED_POLICIES
