"""The three sentence frames of the semantic-role variants.

v1 active           "The {agent} {verb} [the {theme}] {prep} {det}"
v2 passive / event  "The {theme} was {participle} {prep} {det}"; roles without
                    a theme use an event subject ("The meeting took place at the")
v3 relative clause  "The {agent} we saw {verb} [the {theme}] {prep} {det}"
"""

PARTICIPLES = {
    "put": "put", "gave": "given", "sent": "sent", "took": "taken",
    "drew": "drawn", "wrote": "written", "made": "made", "kept": "kept",
    "brought": "brought", "held": "held", "drove": "driven", "ran": "run",
    "sold": "sold", "taught": "taught", "found": "found", "left": "left",
    "built": "built", "threw": "thrown", "spoke": "spoken", "read": "read",
    "sang": "sung", "bought": "bought", "got": "got", "hid": "hidden",
    "laid": "laid", "set": "set", "cut": "cut", "chose": "chosen",
}

EVENT_SUBJECTS = {
    "Time": ["meeting", "lesson", "ceremony", "rehearsal", "interview",
             "festival", "journey", "celebration", "concert", "match",
             "storm", "parade", "wedding", "protest", "auction", "seminar"],
    "Path": ["parade", "convoy", "procession", "tour", "expedition",
             "caravan", "march", "race", "pipeline", "trail", "shipment",
             "patrol"],
    "Topic": ["lecture", "meeting", "report", "debate", "article",
              "discussion", "story", "letter", "argument", "film", "song",
              "chapter"],
}

EVENT_VERBS = {
    "Time": ["took place", "was held", "happened", "started", "began", "ended"],
    "Path": ["passed", "went", "travelled", "moved", "marched"],
    "Topic": ["was", "seemed to be"],
}


def participle(verb: str):
    if verb in PARTICIPLES:
        return PARTICIPLES[verb]
    if verb.endswith("ed"):
        return verb
    return None


def role_frames(role: str, lexicon: dict, rng):
    """[(variant key, frame name, uses agent, builder)] for one role.

    A builder maps (agent, verb, theme, prep, det) to a sentence or None.
    The passive builder draws event subjects from `rng`, so the frames must
    be built with the same generator that drives the sampling.
    """
    themed = bool(lexicon["themes"])

    def active(agent, verb, theme, prep, det):
        core = f"The {agent} {verb}"
        if themed and theme:
            core += f" the {theme}"
        return f"{core} {prep} {det}".strip()

    def passive(agent, verb, theme, prep, det):
        part = participle(verb)
        if themed and theme and part:
            return f"The {theme} was {part} {prep} {det}".strip()
        events = EVENT_SUBJECTS.get(role)
        if events:
            event = rng.choice(events)
            event_verb = rng.choice(EVENT_VERBS[role])
            return f"The {event} {event_verb} {prep} {det}".strip()
        return None

    def relative(agent, verb, theme, prep, det):
        core = f"The {agent} we saw {verb}"
        if themed and theme:
            core += f" the {theme}"
        return f"{core} {prep} {det}".strip()

    return [("v1", "active_new", True, active),
            ("v2", "passive_event", False, passive),
            ("v3", "relative_clause", True, relative)]
