"""Transparent synonym / abbreviation / code-switch expansion lexicon.

Why this exists
---------------
Pure lexical retrieval (BM25 + TF-IDF) has a vocabulary gap: a patient who
asks about "shots for my baby", "BP jaanch" or "benne novu" (romanised
Kannada for back pain) shares almost no tokens with the document that
answers them. Dense embeddings close that gap opaquely. This lexicon closes
part of it *transparently*: every mapping is a readable line of data, the
API reports which terms were added (`expanded_terms`), and `GET /lexicon`
serves the whole table. Nothing is learned, nothing is hidden.

How expansion works (symmetric canonicalisation)
------------------------------------------------
Each group maps trigger terms to canonical term(s) -- usually the wording
the corpus itself uses. Expansion ADDS the canonical term(s) to a token
list when a trigger is present and the canonical term is not already
there. The same function runs on documents and on queries, so the mapping
is symmetric: query "shots" gains "vaccination" and matches a document
that says "vaccination"; a document that only said "shots" would gain
"vaccination" and match a query that says "vaccination".

Adding (rather than replacing) keeps the original wording searchable, and
adding each canonical term at most once per text avoids inflating term
frequency just because a synonym was repeated.

Honesty notes
-------------
- This is a small hand-written SYNTHETIC lexicon, built for this demo
  corpus. The romanised Kannada/Hindi entries are common everyday words
  (novu = pain, dard = pain, magu = baby/child, baccha = child, ...),
  spelled the way people type them in Latin script; spelling varies in
  the wild and this table covers only the variants listed.
- Because the same author wrote the lexicon and the hard eval queries,
  the measured gain on those queries is an upper bound on what a lexicon
  like this does for *seen* vocabulary, not evidence it generalises to
  unseen phrasing. Embeddings remain the roadmap answer for that.
- "mi" -> myocardial infarction is included as a standard abbreviation
  even though no document in the synthetic corpus is about MI; it is
  therefore untested by the eval set, and the README says so.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpansionGroup:
    canonical: tuple[str, ...]  # terms added when a trigger fires
    triggers: tuple[str, ...]  # single tokens that fire the group
    note: str
    phrases: tuple[tuple[str, str], ...] = ()  # adjacent token pairs that fire it


# fmt: off
GROUPS: tuple[ExpansionGroup, ...] = (
    # --- clinical abbreviations / synonyms (English) ---
    ExpansionGroup(("vaccination",), ("shots", "shot", "jab", "jabs", "vaccine", "vaccines",
                                      "immunisation", "immunization", "lasike", "tika"),
                   "shots/jab (EN), lasike (romanised Kannada), tika (romanised Hindi) = vaccination"),
    ExpansionGroup(("diabetes", "glucose"), ("sugar", "sugary"),
                   "sugar (everyday wording) = diabetes / glucose"),
    ExpansionGroup(("hypertension",), ("bp",),
                   "BP = blood pressure = hypertension",
                   phrases=(("blood", "pressure"),)),
    ExpansionGroup(("myocardial", "infarction"), ("mi",),
                   "MI = myocardial infarction (no MI doc in synthetic corpus; untested)",
                   phrases=(("heart", "attack"),)),
    ExpansionGroup(("intravenous",), ("iv", "drip"),
                   "IV / drip = intravenous"),
    ExpansionGroup(("children",), ("baby", "infant", "child", "magu", "baccha", "shishu"),
                   "baby/infant (EN), magu (Kn), baccha/shishu (Hi) = children"),
    ExpansionGroup(("schedule",), ("timetable",),
                   "timetable = schedule"),
    ExpansionGroup(("refund", "refunds"), ("moneyback",),
                   "money back / paisa vapas (Hi) / hana vapas (Kn+Hi) = refund",
                   phrases=(("money", "back"), ("paisa", "vapas"), ("hana", "vapas"))),
    ExpansionGroup(("reschedule",), ("postpone", "postponed"),
                   "postpone = reschedule"),
    ExpansionGroup(("appointment",), ("bheti", "mulakat"),
                   "bheti (Kn), mulakat (Hi) = appointment/visit"),
    ExpansionGroup(("cancelled",), ("cancel", "cancellation", "radda", "radd"),
                   "cancel (EN), radda (Kn), radd (Hi) = cancelled"),
    ExpansionGroup(("running",), ("jog", "jogging", "run", "odu", "daud"),
                   "jog/run (EN), odu (Kn), daud (Hi) = running"),
    ExpansionGroup(("surgical",), ("surgery", "operation"),
                   "surgery/operation = surgical"),
    ExpansionGroup(("medication",), ("medicine", "medicines", "aushadhi", "dawai", "dava"),
                   "medicine (EN), aushadhi (Kn), dawai (Hi) = medication"),
    ExpansionGroup(("mri",), ("magnet",),
                   "magnet scan (everyday wording) = MRI"),
    ExpansionGroup(("check",), ("test", "tests", "pareekshe", "jaanch"),
                   "test (EN), pareekshe (Kn), jaanch (Hi) = check"),
    ExpansionGroup(("infection",), ("sonku", "sankraman"),
                   "sonku (Kn), sankraman (Hi) = infection"),
    ExpansionGroup(("clinic",), ("aspatre", "aspatal", "hospital"),
                   "aspatre (Kn), aspatal (Hi) = hospital/clinic"),
    ExpansionGroup(("blood",), ("rakta", "khoon"),
                   "rakta (Kn), khoon (Hi) = blood"),
    # --- romanised Kannada / Hindi code-switch terms ---
    ExpansionGroup(("pain",), ("novu", "dard", "ache"),
                   "novu (Kn), dard (Hi), ache (EN) = pain"),
    ExpansionGroup(("back",), ("benne", "kamar", "peeth"),
                   "benne (Kn), kamar/peeth (Hi) = back"),
    ExpansionGroup(("knee",), ("monakaalu", "ghutna"),
                   "monakaalu (Kn), ghutna (Hi) = knee"),
    ExpansionGroup(("fever",), ("jvara", "jwara", "bukhar"),
                   "jvara (Kn), bukhar (Hi) = fever"),
    ExpansionGroup(("exercises",), ("vyayama", "kasrat", "exercise"),
                   "vyayama (Kn), kasrat (Hi) = exercises"),
    ExpansionGroup(("dietary", "foods"), ("aahara", "khana", "diet"),
                   "aahara (Kn), khana (Hi), diet (EN) = dietary/foods"),
    ExpansionGroup(("salary",), ("sambala", "tankhwah"),
                   "sambala (Kn), tankhwah (Hi) = salary"),
    ExpansionGroup(("leave",), ("raje", "chhutti"),
                   "raje (Kn), chhutti (Hi) = leave"),
    ExpansionGroup(("insurance",), ("vime", "bima"),
                   "vime (Kn), bima (Hi) = insurance"),
    ExpansionGroup(("wound",), ("gaya", "ghaav"),
                   "gaya (Kn), ghaav (Hi) = wound"),
)
# fmt: on

_TRIGGER_INDEX: dict[str, ExpansionGroup] = {
    trigger: group for group in GROUPS for trigger in group.triggers
}
_PHRASE_INDEX: dict[tuple[str, str], ExpansionGroup] = {
    phrase: group for group in GROUPS for phrase in group.phrases
}


def expansion_terms(tokens: list[str]) -> list[str]:
    """Canonical terms to ADD for these tokens (deduplicated, stable order).

    A canonical term is only returned if it is not already in `tokens`, so
    expanding text that already uses the corpus wording is a no-op.
    """
    present = set(tokens)
    fired: list[ExpansionGroup] = []
    for token in tokens:
        group = _TRIGGER_INDEX.get(token)
        if group is not None and group not in fired:
            fired.append(group)
    for pair in zip(tokens, tokens[1:]):
        group = _PHRASE_INDEX.get(pair)
        if group is not None and group not in fired:
            fired.append(group)
    added: list[str] = []
    for group in fired:
        for term in group.canonical:
            if term not in present and term not in added:
                added.append(term)
    return added


def expand_tokens(tokens: list[str]) -> list[str]:
    """Original tokens plus any canonical expansion terms (symmetric)."""
    return tokens + expansion_terms(tokens)


def lexicon_as_dict() -> dict:
    """JSON-serialisable view served by GET /lexicon."""
    return {
        "note": (
            "Hand-written synthetic lexicon. Expansion adds canonical terms to "
            "both documents and queries (symmetric). Romanised Kannada/Hindi "
            "spellings are the variants listed here only."
        ),
        "groups": [
            {
                "canonical": list(g.canonical),
                "triggers": list(g.triggers),
                "phrases": [" ".join(p) for p in g.phrases],
                "note": g.note,
            }
            for g in GROUPS
        ],
    }
