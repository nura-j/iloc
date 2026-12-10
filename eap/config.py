from dataclasses import dataclass
from typing import List, Literal, Optional

from .attribute import METHODS

Method = Literal['EAP', 'EAP-IG-inputs', 'EAP-IG-inputs-vary-length', 'clean-corrupted',
                 'EAP-IG-activations', 'information-flow-routes', 'exact']
Selection = Literal['topn', 'greedy']
SELECTIONS = ('topn', 'greedy')


@dataclass
class EAPConfig:
    """Circuit discovery settings for EAPAnalyzer.

    Defaults are the paper settings: EAP-IG on the inputs with three
    integrated-gradient steps and batches of ten pairs. The paper runs set
    top_k and k_sweep per model (the exported circuit uses the largest budget
    of the sweep) and choose the budget k* afterwards from the measured
    faithfulness; see the discovery module.
    """

    method: Method = 'EAP-IG-inputs'
    ig_steps: int = 3
    # How a budget of k edges becomes a circuit: 'topn' keeps the k highest
    # |scores| and then drops edges that do not connect the input to the
    # logits (so fewer than k can remain); 'greedy' grows a connected circuit
    # from the logits upwards, adding the best-scoring edge whose child is
    # already in the circuit, until it has k edges.
    selection: Selection = 'topn'
    top_k: int = 200
    batch_size: int = 10
    # Edge budgets at which faithfulness is also measured. Attribution does not
    # depend on the budget and top-k circuits are nested, so each budget costs
    # one extra evaluation.
    k_sweep: Optional[List[int]] = None
    track_last_token_only: bool = False

    # Write the scored graph as <log_dir>/eap_graphs/<model>_graph_step_<step>.{json,pt}.
    log_dir: Optional[str] = None
    save_json: bool = True
    save_pt: bool = True

    # Validation statistics: epsilon-minimality and a size-matched permutation
    # test. Slow (about 1200 circuit evaluations); off in the paper runs.
    compute_validation: bool = False
    epsilon: float = 0.05
    n_permutations: int = 100
    validation_verbose: bool = True

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}, got {self.selection!r}")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.ig_steps <= 0 or self.batch_size <= 0:
            raise ValueError("ig_steps and batch_size must be positive")
        if self.k_sweep is not None and any(k <= 0 for k in self.k_sweep):
            raise ValueError("every k_sweep budget must be positive")
