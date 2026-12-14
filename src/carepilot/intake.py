"""Turn a free-text intake / care-plan note into the structured requirements the scheduler needs.

Rule-based extractor (fast, explainable, no PHI leaves the system). The eval in evals/ measures it field by
field on labelled notes, including negations and indirect wording, so an LLM extractor can be compared on the
same test set later.
"""
from __future__ import annotations

import re

LEVEL_CUES = [  # checked from highest to lowest: the note's most skilled task decides the level
    ("LPN", r"\b(lpn|nurse|injections?|insulin|wound care|medication administration|g-?tube|tube feeding)\b"),
    ("CNA", r"\b(cna|hoyer|mechanical lift|transfers?|catheter|incontinence care|bed[- ]bound)\b"),
    ("HHA", r"\b(hha|home health aide|bathing|showering|dressing|toileting|personal care)\b"),
    ("Companion", r"\b(companion(ship)?|errands|light housekeeping|meal prep|social|accompany)\b"),
]
LANGS = {"Spanish": r"\b(spanish|espa[nñ]ol)\b", "Vietnamese": r"\bvietnamese\b"}
NEG = r"(no|not|never|without|doesn'?t|does not|isn'?t|is not)"


def _negated(text: str, start: int) -> bool:
    window = text[max(0, start - 28):start]
    return re.search(rf"\b{NEG}\b[^.;,]*$", window) is not None


def extract(note: str) -> dict:
    t = note.lower()
    level = next((lvl for lvl, pat in LEVEL_CUES if re.search(pat, t)), "HHA")

    language = "English"
    for lang, pat in LANGS.items():
        m = re.search(pat, t)
        if m and not _negated(t, m.start()):
            language = lang

    gender = None
    m = re.search(r"\b(prefers?|requests?|wants?|only|requires?)\b[^.;]*?\b(female|woman|women|lady|male|man|men|gentleman)\b", t)
    if m:
        gender = "F" if m.group(2) in {"female", "woman", "women", "lady"} else "M"
    else:  # noun-first wording: "Gentleman caregiver requested", "female aide preferred"
        m = re.search(r"\b(female|woman|lady|male|man|gentleman)\s+(caregiver|aide|helper)s?\s+(requested|preferred|only|needed)", t)
        if m:
            gender = "F" if m.group(1) in {"female", "woman", "lady"} else "M"

    pets = False
    m = re.search(r"\b(dog|dogs|cat|cats|pet|pets|parrot)\b", t)
    if m and not _negated(t, m.start()):
        pets = True

    smoke_free = bool(re.search(r"\b(smoke[- ]free|non[- ]?smok\w*|no smoking|oxygen)\b", t))
    hours = None
    m = re.search(r"(\d{1,2})\s*(?:hours?|hrs?)\s*(?:a|per|/)\s*(?:day|visit)", t)
    if m:
        hours = int(m.group(1))
    return {"required_level": level, "language": language, "gender_preference": gender, "has_pets": pets,
            "smoke_free_required": smoke_free, "hours_per_visit": hours}
