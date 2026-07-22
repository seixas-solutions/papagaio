"""Filler-word lexicons for pt-BR and en-US.

Fillers sit in two tiers because they carry very different risk:

* **hesitation** — non-lexical sounds ("uhh", "hmm", "ãh") that exist in no
  dictionary. Removing them is essentially always right.
* **discourse** — real words used as verbal tics ("tipo", "like", "sabe",
  "you know"). These are fillers only *in context*: "tipo assim, eu acho" is a
  tic, "um tipo de café" is not. The detector demands extra evidence (an
  adjacent pause, an abnormally long vowel, or a repetition) before cutting one.

Two traps this file exists to avoid:

1. **"é"** is Brazil's most frequent hesitation sound *and* the third-person
   copula ("ele é bom"). It can never be a hesitation-tier entry. As a filler it
   is drawled — the duration heuristic in :mod:`papagaio.nlp.fillers` separates
   the two far more reliably than the spelling does.
2. **Cross-language homographs.** ``filler_languages`` defaults to both pt and
   en, and English "um"/"ah"/"eh" collide with Portuguese "um" (a/one), "ah"
   and "é". Every homograph therefore lives in the discourse tier, never in
   hesitation, so merging two languages can't make one of them destructive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["FillerLexicon", "LEXICONS", "AMBIGUOUS", "get_lexicon"]


# Tokens that are hesitations in one language and content words in another (or
# in the same one). Always contextual, never auto-cut.
AMBIGUOUS: set[str] = {"é", "eh", "ah", "um", "ó", "a", "e", "o"}


# --- Portuguese (Brazil) -----------------------------------------------------

PT_HESITATION: set[str] = {
    # Elongations and nasal hesitations with no lexical reading.
    "éé", "ééé", "éééé", "ehh", "ehhh", "ahh", "ahhh", "ãh", "ã", "ãn", "ahn",
    "ahm", "hum", "humm", "hmm", "hm", "mm", "mhm", "uhm", "uh", "unh",
}

PT_DISCOURSE: set[str] = {
    # Homographs — only fillers when drawled or pause-flanked (see AMBIGUOUS).
    "é", "eh", "ah",
    # Genuine verbal tics.
    "tipo", "tipo assim", "assim ó", "então assim", "quer dizer", "sabe",
    "sabe como é", "entende", "entendeu", "né", "meio que", "tipo que",
    "digamos assim", "vamos dizer assim", "aí tipo", "e tal", "e coisa e tal",
    "essas coisas", "no caso assim", "basicamente", "literalmente",
    "praticamente", "enfim assim",
}

# Load-bearing words that must survive even if a user adds them to a filler list.
PT_PROTECTED: set[str] = {"não", "sim", "mas", "porque", "quando", "onde", "um", "uma"}


# --- English -----------------------------------------------------------------

EN_HESITATION: set[str] = {
    "uh", "uhh", "uhhh", "umm", "ummm", "er", "err", "erm", "ahh", "hmm", "hm",
    "mm", "mhm", "mmm", "huh",
}

EN_DISCOURSE: set[str] = {
    # Homographs with Portuguese / with English content words.
    "um", "ah", "eh",
    # Genuine verbal tics.
    "like", "you know", "i mean", "sort of", "kind of", "kinda", "sorta",
    "you know what i mean", "or something", "and stuff", "and all that",
    "basically", "literally", "actually", "obviously", "i guess", "let's say",
    "so yeah", "right",
}

EN_PROTECTED: set[str] = {"no", "yes", "but", "so", "well", "not", "one"}


@dataclass(slots=True)
class FillerLexicon:
    """Per-language filler vocabulary."""

    language: str
    hesitation: set[str] = field(default_factory=set)
    discourse: set[str] = field(default_factory=set)
    protected: set[str] = field(default_factory=set)

    @property
    def max_phrase_len(self) -> int:
        """Longest phrase (in words) worth considering when matching."""
        return max((len(p.split()) for p in self.hesitation | self.discourse), default=1)

    def classify(self, phrase: str) -> str | None:
        """Return ``'hesitation'``, ``'discourse'`` or ``None`` for `phrase`."""
        p = phrase.strip().lower()
        if p in self.protected:
            return None
        if p in self.hesitation and p not in AMBIGUOUS:
            return "hesitation"
        if p in self.discourse or p in self.hesitation:
            return "discourse"
        return None

    def merged_with(
        self,
        extra: set[str] | None = None,
        protected: set[str] | None = None,
    ) -> FillerLexicon:
        """Copy with user additions applied.

        User-supplied fillers land in the `discourse` tier: they are unverified,
        so they inherit the same contextual guard as built-in risky entries.
        User `protected` entries override both tiers.
        """
        prot = set(self.protected) | {p.lower().strip() for p in (protected or ())}
        return FillerLexicon(
            language=self.language,
            hesitation={h for h in self.hesitation if h not in prot},
            discourse=(set(self.discourse) | {e.lower().strip() for e in (extra or ())}) - prot,
            protected=prot,
        )


LEXICONS: dict[str, FillerLexicon] = {
    "pt": FillerLexicon("pt", PT_HESITATION, PT_DISCOURSE, PT_PROTECTED),
    "en": FillerLexicon("en", EN_HESITATION, EN_DISCOURSE, EN_PROTECTED),
}


def get_lexicon(languages: list[str] | str) -> FillerLexicon:
    """Build a combined lexicon for one or more language codes.

    Unknown codes are ignored and the union of the known ones is returned, so a
    Whisper language guess of ``'gl'`` over Portuguese audio degrades gracefully.
    When languages are merged, one language's protected words suppress the
    other's fillers — the conservative direction.
    """
    if isinstance(languages, str):
        languages = [languages]
    codes = [c.lower().split("-")[0].split("_")[0] for c in languages]
    known = [LEXICONS[c] for c in codes if c in LEXICONS]
    if not known:
        known = list(LEXICONS.values())
    if len(known) == 1:
        return known[0]

    merged = FillerLexicon(language="+".join(lx.language for lx in known))
    for lx in known:
        merged.hesitation |= lx.hesitation
        merged.discourse |= lx.discourse
        merged.protected |= lx.protected
    # A word protected by *any* active language is protected overall.
    merged.hesitation -= merged.protected
    merged.discourse -= merged.protected
    return merged
