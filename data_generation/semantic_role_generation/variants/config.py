from dataclasses import dataclass, field
from typing import Dict, List

ROLES = ["Beneficiary", "Goal", "Instrument", "Location", "Path", "Source", "Time", "Topic"]

# Seed offsets per role. The pools were first generated with
# seed + hash(role) % 1000, which changes with Python's per-process hash seed;
# these are the offsets of the run that produced the paper pools, recovered
# by regenerating each role against the stored pool.
PAPER_ROLE_SEED_OFFSETS = {
    "Beneficiary": 669, "Goal": 949, "Instrument": 406, "Location": 789,
    "Path": 537, "Source": 134, "Time": 685, "Topic": 559,
}


@dataclass
class RoleVariantConfig:
    """Configuration for semantic-role prompt variants.

    The lexicon of each role (agents, verbs, themes, scaffold pairs, fillers,
    foils) is mined with spaCy from filtered role-cross pairs, the
    `<source_dir>/<Role>/<split>/prompts.csv` files written by
    data_generation.scripts.filter_dataset. New sentences are then built in
    three frames: v1 active, v2 passive or event subject, v3 relative clause.

    Defaults are the paper settings: the both_correct pairs filtered with
    Pythia-14M, Pythia-1B and Llama-3.2-1B, 2000 rows per role and variant,
    seed 42 plus the recovered per-role offsets.
    """

    source_dirs: List[str] = field(default_factory=lambda: [
        "./data/semroles_v1_filtered_14m",
        "./data/semroles_v1_filtered_1b",
        "./data/semroles_v1_Llama_3_2_1B_filtered",
    ])
    split: str = "both_correct"
    roles: List[str] = field(default_factory=lambda: list(ROLES))
    n_rows: int = 2000
    seed: int = 42
    # Role -> offset added to seed. A role missing here uses offset 0.
    role_seed_offsets: Dict[str, int] = field(default_factory=lambda: dict(PAPER_ROLE_SEED_OFFSETS))
    # Give up on a variant after n_rows * patience attempts.
    patience: int = 20
    # The dependency parse labels "the" as the subject of a few source prompts,
    # giving sentences like "The the saved the package for the". Such rows are
    # dropped after generation (their base ids are kept as gaps), as in the
    # paper pools.
    drop_determiner_agents: bool = True
    spacy_model: str = "en_core_web_sm"

    def __post_init__(self):
        if self.n_rows <= 0:
            raise ValueError("n_rows must be positive")
        if not self.source_dirs:
            raise ValueError("need at least one source directory")
        unknown = [r for r in self.roles if r not in ROLES]
        if unknown:
            raise ValueError(f"Unknown roles {unknown}; choose from {ROLES}")

    @classmethod
    def small(cls, **kwargs) -> 'RoleVariantConfig':
        """Quick smoke-test setting."""
        defaults = {'n_rows': 20}
        defaults.update(kwargs)
        return cls(**defaults)
