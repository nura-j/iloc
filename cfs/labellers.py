"""Token-role labellers for the attention profiles.

A labeller maps (prompt, token strings, row) to one role per token. Two kinds:

- the linguistic labeller assigns roles shared by all tasks, at two levels:
  'simple' (subject, object, verb, function, entity, other), used to compare
  circuits across tasks, and 'detailed', which splits each simple role into
  subtypes and collapses back to it exactly;
- one task labeller per task family assigns roles specific to that task
  (role filler and scaffold for semantic roles, repeated and distractor
  names for IOI, the two numbers for greater-than).

spaCy (en_core_web_sm) parses the prompt; word roles are aligned to model
tokens through character offsets. Without spaCy the linguistic labeller falls
back to function-word detection and capitalisation, and the task labellers
keep their pattern-based roles.
"""

import re
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

Labeller = Callable[[str, List[str], Optional[Dict]], List[str]]

LINGUISTIC_LEVELS = ("simple", "detailed")

LINGUISTIC_ROLES = ("subject", "object", "verb", "function", "entity", "other")

LINGUISTIC_ROLES_DETAILED = (
    "subject_agent",        # subject of an action verb
    "subject_experiencer",  # subject of a stative verb, a copula or an adjective
    "object_patient",       # direct object
    "object_theme",         # object of a preposition, indirect object
    "verb_action",
    "verb_stative",         # be, have, last, remain, seem, know, ...
    "function_prep",        # prepositions
    "function_det",         # determiners
    "function_aux",         # auxiliaries
    "function_conj",        # coordinating and subordinating conjunctions
    "function_other",       # particles and other function words (to, not, that, so)
    "entity",
    "other",
)

# Detailed role -> simple role.
SIMPLE_ROLE = {r: r.split("_")[0] for r in LINGUISTIC_ROLES_DETAILED}
SIMPLE_ROLE.update({r: r for r in LINGUISTIC_ROLES})

STATIVE_LEMMAS = {"be", "have", "last", "remain", "stay", "seem", "appear", "exist",
                  "know", "believe", "want", "like", "love", "hate", "own", "belong"}

FUNCTION_WORDS = {
    "the", "a", "an", "to", "from", "in", "at", "on", "of", "for",
    "with", "by", "and", "or", "but", "that", "this", "is", "was",
    "were", "are", "been", "being", "have", "has", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "shall",
    "not", "no", "nor", "into", "through", "near", "inside", "about",
    "than", "then", "so", "if", "as", "up", "out", "off", "over",
}


@lru_cache(maxsize=1)
def _spacy():
    """The spaCy pipeline, loaded once; None when spaCy or the model is missing."""
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except (ImportError, OSError):
        return None


def _clean(token_str: str) -> str:
    return token_str.replace("Ġ", " ").replace("▁", " ").lstrip()


def _token_starts(text: str, token_strs: List[str]) -> List[Tuple[int, int]]:
    """(start, end) character span of each token in text, searched left to right.
    A token not found in the text (e.g. BOS) is placed at the current position."""
    spans, pos = [], 0
    for tok in token_strs:
        clean = _clean(tok)
        idx = text.find(clean, pos) if clean else pos
        if idx == -1:
            idx = pos
        spans.append((idx, idx + len(clean)))
        pos = idx + max(len(clean), 1)
    return spans


def mark_span(text: str, start: int, end: int, role: str, token_strs: List[str], roles: List[str]):
    """Set the role of every token overlapping the characters [start, end)."""
    for i, (s, e) in enumerate(_token_starts(text, token_strs)):
        if s < end and e > start:
            roles[i] = role


def align_word_roles(text: str, doc, word_roles: List[str], token_strs: List[str]) -> List[str]:
    """Role of each token: the role of the word covering the token's first character."""
    char_roles = ["other"] * len(text)
    for word, role in zip(doc, word_roles):
        for i in range(word.idx, min(word.idx + len(word.text), len(text))):
            char_roles[i] = role
    if not char_roles:
        return ["other"] * len(token_strs)
    return [char_roles[min(s, len(char_roles) - 1)] for s, _ in _token_starts(text, token_strs)]


# ---------------------------------------------------------------------------
# Linguistic roles
# ---------------------------------------------------------------------------

def _word_role(word) -> str:
    if word.dep_ in ("nsubj", "nsubjpass"):
        return "subject"
    if word.dep_ in ("dobj", "pobj", "iobj", "dative"):
        return "object"
    if word.pos_ == "VERB":
        return "verb"
    if word.ent_type_:
        return "entity"
    if word.text.lower() in FUNCTION_WORDS or word.pos_ in ("DET", "ADP", "CCONJ", "SCONJ", "AUX", "PART"):
        return "function"
    return "other"


def _detailed_role(word) -> str:
    simple = _word_role(word)
    if simple == "subject":
        head = word.head
        stative = (head.lemma_.lower() in STATIVE_LEMMAS or head.pos_ in ("ADJ", "AUX")
                   or any(c.dep_ in ("acomp", "attr") for c in head.children))
        return "subject_experiencer" if stative else "subject_agent"
    if simple == "object":
        return "object_patient" if word.dep_ == "dobj" else "object_theme"
    if simple == "verb":
        return "verb_stative" if word.lemma_.lower() in STATIVE_LEMMAS else "verb_action"
    if simple == "function":
        return {"ADP": "function_prep", "DET": "function_det", "AUX": "function_aux",
                "CCONJ": "function_conj", "SCONJ": "function_conj"}.get(word.pos_, "function_other")
    return simple


_DETS = {"the", "a", "an", "this", "that"}
_AUX = {"is", "was", "were", "are", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "shall"}
_CONJ = {"and", "or", "but", "nor", "if", "than", "so"}
_PREPS = {"to", "from", "in", "at", "on", "of", "for", "with", "by", "into", "through",
          "near", "inside", "about", "up", "out", "off", "over", "as"}


def heuristic_linguistic(token_strs: List[str], level: str = "simple") -> List[str]:
    """Function words, capitalised tokens as entities, everything else other."""
    roles = []
    for tok in token_strs:
        clean = tok.replace("Ġ", "").replace("▁", "").strip()
        low = clean.lower()
        if low in FUNCTION_WORDS:
            if level == "simple":
                roles.append("function")
            else:
                roles.append("function_det" if low in _DETS else "function_aux" if low in _AUX
                             else "function_conj" if low in _CONJ else "function_prep" if low in _PREPS
                             else "function_other")
        elif clean and clean[0].isupper():
            roles.append("entity")
        else:
            roles.append("other")
    return roles


def linguistic_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """Simple shared roles: subject, object, verb, function, entity, other."""
    nlp = _spacy()
    if nlp is None:
        return heuristic_linguistic(token_strs)
    doc = nlp(text)
    return align_word_roles(text, doc, [_word_role(w) for w in doc], token_strs)


def detailed_linguistic_labeller(text: str, token_strs: List[str],
                                 meta: Optional[Dict] = None) -> List[str]:
    """Detailed shared roles (LINGUISTIC_ROLES_DETAILED); SIMPLE_ROLE maps each
    token's role to the role linguistic_labeller gives it."""
    nlp = _spacy()
    if nlp is None:
        return heuristic_linguistic(token_strs, "detailed")
    doc = nlp(text)
    return align_word_roles(text, doc, [_detailed_role(w) for w in doc], token_strs)


def get_linguistic_labeller(level: str = "simple") -> Tuple[tuple, Labeller]:
    """(roles, labeller) for the 'simple' or 'detailed' shared roles."""
    if level == "simple":
        return LINGUISTIC_ROLES, linguistic_labeller
    if level == "detailed":
        return LINGUISTIC_ROLES_DETAILED, detailed_linguistic_labeller
    raise ValueError(f"level must be one of {LINGUISTIC_LEVELS}")


def to_simple_profile(profile: Dict[str, float]) -> Dict[str, float]:
    """Sum a detailed profile into the simple roles (a simple profile is unchanged)."""
    out = {r: 0.0 for r in LINGUISTIC_ROLES}
    for role, w in profile.items():
        out[SIMPLE_ROLE.get(role, "other")] += w
    return out


# ---------------------------------------------------------------------------
# Semantic-role binding
# ---------------------------------------------------------------------------

SEMROLE_TASK_ROLES = ("role_filler", "scaffold_prep", "scaffold_det", "predicate_verb",
                      "agent", "theme", "modifier", "other")
SCAFFOLD_PREPS = {"in", "at", "near", "inside", "to", "for", "from", "with",
                  "using", "about", "of", "through", "into", "on"}
SCAFFOLD_PHRASES = {"in the", "at the", "near the", "inside the", "to the", "for the",
                    "from the", "with a", "with the", "using a", "about the", "of the",
                    "through the", "into the", "at", "on"}


def semrole_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """Scaffold preposition and determiner, role filler (meta['target_word']),
    predicate verb, agent, theme and modifiers."""
    roles = ["other"] * len(token_strs)
    lower = text.lower()
    for phrase in SCAFFOLD_PHRASES:
        idx = lower.rfind(phrase)
        if idx == -1:
            continue
        pos = idx
        for part in phrase.split():
            p = lower.find(part, pos)
            if p == -1:
                continue
            if part in SCAFFOLD_PREPS:
                mark_span(text, p, p + len(part), "scaffold_prep", token_strs, roles)
            elif part in ("the", "a", "an"):
                mark_span(text, p, p + len(part), "scaffold_det", token_strs, roles)
            pos = p + len(part)

    target = str((meta or {}).get("target_word", "") or "")
    if target:
        idx = text.rfind(target)
        if idx != -1:
            mark_span(text, idx, idx + len(target), "role_filler", token_strs, roles)

    nlp = _spacy()
    if nlp is not None:
        for w in nlp(text):
            span = (w.idx, w.idx + len(w.text))
            if w.pos_ == "VERB" and roles[0] != "scaffold_prep":
                mark_span(text, *span, "predicate_verb", token_strs, roles)
            elif w.dep_ in ("nsubj", "nsubjpass"):
                mark_span(text, *span, "agent", token_strs, roles)
            elif w.dep_ == "dobj":
                mark_span(text, *span, "theme", token_strs, roles)
            elif w.pos_ in ("ADJ", "ADV") and w.dep_ in ("amod", "advmod"):
                mark_span(text, *span, "modifier", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# IOI
# ---------------------------------------------------------------------------

IOI_TASK_ROLES = ("repeated_name", "first_occurrence", "distractor_name", "io_position",
                  "context_verb", "context_setting", "other")


def ioi_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """Mentions of meta['target_word'] and meta['incorrect_word'], the final
    'to' and the root verb."""
    roles = ["other"] * len(token_strs)
    meta = meta or {}
    target = str(meta.get("target_word", "") or "").strip()
    incorrect = str(meta.get("incorrect_word", "") or "").strip()
    if target:
        hits = [m.start() for m in re.finditer(re.escape(target), text)]
        if len(hits) >= 2:
            mark_span(text, hits[0], hits[0] + len(target), "first_occurrence", token_strs, roles)
            mark_span(text, hits[1], hits[1] + len(target), "repeated_name", token_strs, roles)
        elif len(hits) == 1:
            mark_span(text, hits[0], hits[0] + len(target), "repeated_name", token_strs, roles)
    if incorrect:
        idx = text.find(incorrect)
        if idx != -1:
            mark_span(text, idx, idx + len(incorrect), "distractor_name", token_strs, roles)
    m = re.search(r"\bto\s*$", text)
    if m:
        mark_span(text, m.start(), m.end(), "io_position", token_strs, roles)
    nlp = _spacy()
    if nlp is not None:
        for w in nlp(text):
            if w.pos_ == "VERB" and w.dep_ == "ROOT":
                mark_span(text, w.idx, w.idx + len(w.text), "context_verb", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# Greater-than
# ---------------------------------------------------------------------------

GT_TASK_ROLES = ("first_number", "second_number", "comparison_from", "comparison_to",
                 "year_marker", "subject_noun", "predicate_verb", "other")


def gt_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """The start year, the final two-digit prefix, 'from' / 'to', 'the year',
    the subject noun and the root verb."""
    roles = ["other"] * len(token_strs)
    years = list(re.finditer(r"\b1[0-9]{3}\b", text))
    if years:
        mark_span(text, years[0].start(), years[0].end(), "first_number", token_strs, roles)
    m = re.search(r"the year (\d{2})$", text)
    if m:
        mark_span(text, m.start(1), m.end(1), "second_number", token_strs, roles)
    for pattern, role in ((r"\bfrom\b", "comparison_from"), (r"\bto\b", "comparison_to")):
        m = re.search(pattern, text)
        if m:
            mark_span(text, m.start(), m.end(), role, token_strs, roles)
    for m in re.finditer(r"\bthe year\b", text):
        mark_span(text, m.start(), m.end(), "year_marker", token_strs, roles)
    nlp = _spacy()
    if nlp is not None:
        for w in nlp(text):
            if w.dep_ in ("nsubj", "nsubjpass"):
                mark_span(text, w.idx, w.idx + len(w.text), "subject_noun", token_strs, roles)
            elif w.pos_ == "VERB" and w.dep_ == "ROOT":
                mark_span(text, w.idx, w.idx + len(w.text), "predicate_verb", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# Subject-verb agreement
# ---------------------------------------------------------------------------

SVA_TASK_ROLES = ("subject_det", "subject_head", "attractor_link", "attractor", "other")
SVA_DETERMINERS = {"the", "a", "an", "this", "that", "these", "those", "some", "all", "every", "each",
                   "most", "many", "few", "several"}
SVA_LINKS = {"of", "about", "by", "from", "with", "to", "for", "on", "in", "who", "that", "which", "whom"}


def sva_labeller(text: str, token_strs: List[str], meta: Optional[Dict] = None) -> List[str]:
    """The subject's determiner and head noun, the word that opens the
    modifier ('of', 'about', 'who', 'that', ...) and the modifier's last word,
    the attractor noun of the prepositional and relative-clause variants."""
    roles = ["other"] * len(token_strs)
    words = [(m.start(), m.end(), m.group()) for m in re.finditer(r"[A-Za-z']+", text)]
    if not words:
        return roles
    start = 1 if words[0][2].lower() in SVA_DETERMINERS else 0
    if start:
        mark_span(text, words[0][0], words[0][1], "subject_det", token_strs, roles)
    link = next((i for i in range(start + 1, len(words)) if words[i][2].lower() in SVA_LINKS), None)
    head = (link if link is not None else len(words)) - 1
    if head >= start:
        mark_span(text, words[head][0], words[head][1], "subject_head", token_strs, roles)
    if link is not None:
        mark_span(text, words[link][0], words[link][1], "attractor_link", token_strs, roles)
        if len(words) - 1 > link:
            mark_span(text, words[-1][0], words[-1][1], "attractor", token_strs, roles)
    return roles


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TASK_LABELLERS: Dict[str, Tuple[tuple, Labeller]] = {
    "SemanticRoles": (SEMROLE_TASK_ROLES, semrole_labeller),
    "IOI": (IOI_TASK_ROLES, ioi_labeller),
    "GreaterThan": (GT_TASK_ROLES, gt_labeller),
    "SVA": (SVA_TASK_ROLES, sva_labeller),
}


def get_task_labeller(task_family: str) -> Tuple[Optional[tuple], Optional[Labeller]]:
    """(roles, labeller) of a task family; (None, None) if the family has none."""
    return TASK_LABELLERS.get(task_family, (None, None))


def register_task_labeller(task_family: str, roles: tuple, labeller: Labeller):
    """Add a labeller for a new task family. roles should end with 'other'."""
    TASK_LABELLERS[task_family] = (tuple(roles), labeller)
