from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Iterable, Optional, Tuple

ILP_VERSION = "1.2"


@dataclass(frozen=True)
class ILPConfig:
    """Settings of the clause learner.

    Pool A fills fixed templates with thresholds taken from the positive
    training circuits. Pool B is a beam search over relational clauses
    (edges, node types, depth bounds and depth gaps).

    ILPConfig() is the improved setting; ILPConfig.paper() reproduces the
    paper exactly (every field below at its paper value). They differ in:

    - train_splits='all' learns from every split of the training variants
      instead of the first one (more positive circuits per task);
    - ports=True adds which input of a head an edge feeds (query, key or
      value): composition motifs for Pool A, pb_port atoms for Pool B;
    - input_type='input' gives the input (embedding) node its own type. The
      stored records type it 'mlp', so it counted as an MLP block in sizes,
      ratios, depths, edge types and motifs;
    - readout_skips=False checks skip connections only between components.
      Edges into the readout (not a stored node) counted as edges to layer 0;
    - drop_constant_motifs=True leaves out of the Pool A templates the motifs
      (and the skip-connection and hub templates) that hold for every
      training circuit, positive and negative, since they cannot separate them.

    Three further facts are off in both (opt-in):

    - head_types=True adds each head's type (previous-token, current-token,
      sink, duplicate-token, induction, copying; cfs.head_types), the same in
      every model and independent of the task prompts: pb_headtype atoms for
      Pool B, has_<type> and previous_to_induction motifs for Pool A. A head has
      every type whose score reaches its threshold (head_type_thresholds);
    - readout=True adds pb_readout(U): U has an edge into the logits;
    - strong_edges=f marks the fraction f of a circuit's edges (between
      components, by |score|) as strong: pb_strong(U, V).

    negation=True lets a clause say what a circuit does not contain: a Pool B
    clause may end in \+ (P), P a pattern of one edge and up to
    negation_literals constraints over its own variables (W0, W1), and a
    Pool A clause in \+ has_motif(C, m). selection='validation' chooses
    between the Pool A and Pool B clause by their F1 on held-out training
    groups (models, or prompt variants within one model) instead of training F1.

    min_faithfulness=f (off in both: None) uses only circuits whose
    faithfulness at their budget is at least f, for every task and model:
    a circuit that keeps little of the model's behaviour on its prompts is
    left out of training, held-out tests and retrieval.

    functional=True (off in both) adds facts from the Causal Functional
    Signature of each circuit: functional motifs for Pool A, pb_dla and
    pb_role atoms for Pool B. It needs a signature for every circuit. Role
    facts describe the tokens a head attends to, so they also reflect how
    each task's prompts are worded; functional_roles=False keeps the DLA facts only.
    """

    preset: str = "improved"

    # Training data
    train_splits: str = "all"            # 'first' or 'all' splits of each training variant
    min_faithfulness: Optional[float] = None   # leave out circuits below this faithfulness

    # Facts
    ports: bool = True
    input_type: str = "input"            # type of the input node: 'input' or 'mlp' (as stored)
    readout_skips: bool = False          # count edges into the readout as edges to layer 0
    drop_constant_motifs: bool = True
    head_types: bool = False
    head_type_thresholds: Tuple[Tuple[str, float], ...] = (
        ("previous_token", 0.4), ("current_token", 0.4), ("sink", 0.8), ("duplicate_token", 0.4),
        ("induction", 0.4), ("copying", 0.7))
    head_type_names: Tuple[str, ...] = ("previous_token", "current_token", "sink", "duplicate_token",
                                        "induction", "copying")
    readout: bool = False
    strong_edges: float = 0.0            # fraction of edges marked strong; 0: off

    # Negation and selection
    negation: bool = False               # clauses may end in \+ (pattern) / \+ has_motif(C, m)
    negation_literals: int = 3           # constraints of a negated pattern (besides its edge)
    selection: str = "train"             # choose A or B by 'train' F1 or by inner 'validation'
    validation_folds: int = 3
    functional: bool = False
    functional_epsilon: float = 0.05     # |DLA| from which a component is signed pos / neg
    functional_roles: bool = True        # also attention roles (these depend on the prompts' wording)

    # Pool A
    motif_metric: str = "attr_ig"        # ranking of discriminative motifs
    max_ranked_motifs: int = 8
    template_motifs: int = 4             # top motifs that get their own template
    common_motif_templates: int = 2      # motifs shared by all positives that get a template
    layer_margin: int = 1                # Lmin >= min - margin, Lmax =< max + margin
    size_margin: int = 5                 # N < max size + margin
    ratio_margin: float = 0.10           # R > mean attention share - margin
    rel_size_margin: float = 0.05        # S =< max relative size + margin

    # Pool B
    beam_width: int = 8
    max_evaluations: int = 1200          # clauses scored per search
    max_candidates: int = 64             # clauses returned, best first
    max_edges: int = 3
    max_literals: int = 7
    depth_grid: Tuple[float, ...] = (0.25, 0.5, 0.75)   # bounds on relative depth
    gap_grid: Tuple[float, ...] = (0.0, 0.25, 0.5)      # bounds on depth gaps along an edge

    def __post_init__(self):
        for name in ("max_ranked_motifs", "template_motifs", "beam_width", "max_evaluations",
                     "max_candidates", "max_edges", "max_literals"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_edges > 3:
            raise ValueError("Pool B supports at most three edges")
        if self.input_type not in ("input", "mlp"):
            raise ValueError("input_type must be 'input' or 'mlp'")
        if self.train_splits not in ("first", "all"):
            raise ValueError("train_splits must be 'first' or 'all'")
        if self.selection not in ("train", "validation"):
            raise ValueError("selection must be 'train' or 'validation'")
        if self.min_faithfulness is not None and not isinstance(self.min_faithfulness, (int, float)):
            raise ValueError("min_faithfulness must be a number or None")
        if not 0.0 <= self.strong_edges <= 1.0:
            raise ValueError("strong_edges must be a fraction in [0, 1]")
        if self.functional_epsilon < 0:
            raise ValueError("functional_epsilon must be >= 0")
        if self.motif_metric not in ("ig", "gain_ratio", "gini_drop", "attr_ig"):
            raise ValueError("motif_metric must be ig, gain_ratio, gini_drop or attr_ig")

    @classmethod
    def paper(cls) -> "ILPConfig":
        """The settings of the paper (unchanged in every version)."""
        return cls(preset="paper", train_splits="first", ports=False, input_type="mlp",
                   readout_skips=True, drop_constant_motifs=False)

    @classmethod
    def preset_named(cls, name: str) -> "ILPConfig":
        """ILPConfig() for 'improved', ILPConfig.paper() for 'paper'."""
        if name not in ("improved", "paper"):
            raise ValueError(f"unknown preset {name!r}; use 'improved' or 'paper'")
        return cls() if name == "improved" else cls.paper()

    def with_(self, **changes) -> "ILPConfig":
        """A copy with some fields changed, e.g. ILPConfig.paper().with_(ports=True, preset="E2")."""
        return replace(self, **changes)

    def to_dict(self) -> Dict[str, Any]:
        return {"ilp_version": ILP_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ILPConfig":
        """The configuration stored by to_dict. Fields missing from it (files written
        before they existed) take their paper values."""
        paper = asdict(cls.paper())
        values = {f.name: d.get(f.name, paper[f.name]) for f in fields(cls)}
        for name in ("depth_grid", "gap_grid"):
            values[name] = tuple(values[name])
        values["head_type_thresholds"] = tuple(tuple(p) for p in values["head_type_thresholds"])
        values["head_type_names"] = tuple(values["head_type_names"])
        return cls(**values)


def with_facts(config: ILPConfig, head_types: bool = False, readout: bool = False,
               strong_edges: float = 0.0, head_type_names=None, negation: bool = False,
               selection: Optional[str] = None, min_faithfulness: Optional[float] = None) -> ILPConfig:
    """config with the opt-in facts and options turned on, named
    <preset>[_headtypes[-names]][_readout][_strong<f>][_neg][_val][_faith<f>]."""
    names = tuple(head_type_names) if head_type_names else config.head_type_names
    short = {"previous_token": "prev", "current_token": "cur", "sink": "sink", "duplicate_token": "dup",
             "induction": "ind", "copying": "copy"}
    ht = "headtypes" + ("" if names == ILPConfig().head_type_names else "-" + "-".join(short.get(n, n) for n in names))
    parts = [config.preset] + ([ht] if head_types else []) + (["readout"] if readout else []) \
        + ([f"strong{strong_edges:g}"] if strong_edges else []) + (["neg"] if negation else []) \
        + (["val"] if selection == "validation" else []) \
        + ([f"faith{min_faithfulness:g}"] if min_faithfulness is not None else [])
    return config.with_(min_faithfulness=config.min_faithfulness if min_faithfulness is None else min_faithfulness,
                        head_types=config.head_types or head_types, head_type_names=names,
                        readout=config.readout or readout, strong_edges=strong_edges or config.strong_edges,
                        negation=config.negation or negation, selection=selection or config.selection,
                        preset="_".join(parts))


def rules_config(rules: Any) -> ILPConfig:
    """The configuration a rules file was learned with: its 'config' (evaluate_heldout,
    learn_signatures, refit), its items' 'config' or 'preset' (compare_learners); files
    with none of these (the stored paper outputs) were learned with ILPConfig.paper()."""
    if isinstance(rules, dict) and isinstance(rules.get("config"), dict):
        return ILPConfig.from_dict(rules["config"])
    items: Iterable = rules if isinstance(rules, list) else rules.get("rules", []) if isinstance(rules, dict) else []
    items = [item for item in items if isinstance(item, dict)]
    configs = {ILPConfig.from_dict(item["config"]) for item in items if isinstance(item.get("config"), dict)}
    if configs:
        if len(configs) > 1 or len(configs) < len(items) and any("config" not in i for i in items):
            raise ValueError("rules mix ILP settings")
        return configs.pop()
    presets = {item.get("preset", "paper") for item in items} or {"paper"}
    if len(presets) > 1:
        raise ValueError(f"rules mix presets {sorted(presets)}")
    return ILPConfig.preset_named(presets.pop())
