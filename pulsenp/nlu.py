"""Deterministic lead extraction and intent-relevant signal extraction.

Phone parsing is the highest-stakes part of the task ("a wrong phone number is
worse than a missing one"), so it is pure code: digit folding, separator and
emoji stripping, spelled-out Nepali numerals, format validation against
``business_profile.json`` and rejection of the business's own numbers and of
order/transaction ids that merely *look* like phones.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .text import fold_digits, has_devanagari, normalize

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Business profile (validation rules + own numbers)
# ---------------------------------------------------------------------------

def load_profile() -> dict:
    return json.loads((ROOT / "business_profile.json").read_text(encoding="utf-8"))


_PROFILE = load_profile()
_ALLOWED_BRANCHES = next(
    f["allowed_values"] for f in _PROFILE["lead_fields"] if f["key"] == "preferred_branch"
)
_OWN_NUMBERS = {
    re.sub(r"\D", "", n) for n in _PROFILE.get("business_contact_numbers", [])
}

# ---------------------------------------------------------------------------
# Branch normalisation (English / Devanagari / romanised, with noise)
# ---------------------------------------------------------------------------

_BRANCH_SURFACES = {
    "Thamel": [
        "thamel", "tamel", "thaml", "थमेल", "थामेल", "थमल",
    ],
    "Baluwatar": [
        "baluwatar", "baluwat", "balubatar", "baluwatar", "बालुवाटार", "बालुवाटर",
        "बलुवाटार",
    ],
    "Jhamsikhel": [
        "jhamsikhel", "jhamsikel", "jhamsikhel", "jhamsikhal", "jamsikhel",
        "झम्सिखेल", "झम्सीखेल", "झम्सिखल",
    ],
}


def extract_branch(message: str) -> tuple[str | None, str | None]:
    folded = fold_digits(normalize(message)).lower()
    for canonical, surfaces in _BRANCH_SURFACES.items():
        for s in surfaces:
            if s in folded:
                return canonical, s
    return None, None


# ---------------------------------------------------------------------------
# Phone numbers
# ---------------------------------------------------------------------------

# Spelled-out Nepali/romanised number words. 'chha' is also the copula "is";
# it is only read as 6 inside a long run of number words, never on its own.
_NUM_WORDS = {
    "zero": "0", "shunya": "0", "sunya": "0",
    "ek": "1", "one": None,
    "dui": "2", "do": "2", "due": "2", "two": None,
    "tin": "3", "teen": "3", "three": None,
    "char": "4", "chaar": "4", "cahar": "4",
    "panch": "5", "pancha": "5", "paanch": "5", "pach": "5",
    "chha": "6", "chhah": "6", "chah": "6", "cha": "6", "chhe": "6",
    "sat": "7", "saat": "7", "sath": "7",
    "aath": "8", "ath": "8", "aant": "8",
    "nau": "9", "nao": "9", "nauu": "9",
}
_NUM_WORDS = {k: v for k, v in _NUM_WORDS.items() if v is not None}

_PHONE_CUES = re.compile(
    r"\b(number|mobile|phone|contact|call|cell|whatsapp|viber|सम्पर्क|फोन|नम्बर|मोबाइल)\b",
    re.IGNORECASE,
)
_ORDER_CUES = re.compile(
    r"\b(order\s*(id|no|number)?|invoice|transaction|receipt|txn|ref(erence)?)\b",
    re.IGNORECASE,
)

# A run of digits possibly stitched together with separators / emoji.
# ``\W`` matches spaces, punctuation and symbol-category characters (emoji)
# but not letters, so runs stop at the first letter and never merge two
# separate numbers across words.
_DIGIT_RUN = re.compile(r"\d[\d\W]*\d", re.UNICODE)


def _valid_mobile(d: str) -> bool:
    return bool(re.fullmatch(r"9[78]\d{8}", d))


def _valid_landline(d: str) -> bool:
    return bool(re.fullmatch(r"01\d{7}", d))


def _valid_phone(d: str) -> bool:
    return _valid_mobile(d) or _valid_landline(d)


@dataclass
class PhoneResult:
    value: str | None = None
    candidate: str | None = None
    reason: str = "none"
    rejected: list[dict] = field(default_factory=list)


def extract_phone(message: str) -> PhoneResult:
    raw = normalize(message)
    folded = fold_digits(raw)
    low = folded.lower()
    has_order = bool(_ORDER_CUES.search(low))
    has_cue = bool(_PHONE_CUES.search(low))
    result = PhoneResult()

    # 1) Spelled-out numbers: longest run of number words.
    words = re.findall(r"[a-zA-Z]+", low)
    best_run = ""
    run: list[str] = []
    runs: list[str] = []
    for w in words:
        if w in _NUM_WORDS:
            run.append(_NUM_WORDS[w])
        else:
            if len(run) >= 8:
                runs.append("".join(run))
            run = []
    if len(run) >= 8:
        runs.append("".join(run))

    # 2) Digit runs with separators stripped.
    digit_candidates = []
    for m in _DIGIT_RUN.finditer(folded):
        digits = re.sub(r"\D", "", m.group(0))
        if len(digits) >= 7:
            digit_candidates.append((digits, m.group(0)))

    # Prefer an explicit in-range mobile; then landline; then spelled words.
    valid = []
    for digits, surface in digit_candidates:
        if digits in _OWN_NUMBERS:
            result.rejected.append({"candidate": digits, "why": "business-own-number"})
            continue
        if has_order and not has_cue:
            result.rejected.append({"candidate": digits, "why": "order-id-context"})
            continue
        if _valid_mobile(digits):
            valid.append(("mobile", digits, surface))
        elif _valid_landline(digits):
            valid.append(("landline", digits, surface))
        else:
            result.rejected.append({"candidate": digits, "why": "invalid-format"})

    if valid:
        # Prefer an in-range mobile over a landline.
        valid.sort(key=lambda it: (it[0] != "mobile",))
        kind, digits, surface = valid[0]
        result.value = digits
        result.candidate = digits
        result.reason = f"digits:{kind}"
        return result

    for run_digits in runs:
        cand = run_digits[-11:] if len(run_digits) > 11 else run_digits
        # try as a 10-digit mobile, then 9-digit landline
        for sub in (cand[-10:], cand[-9:]):
            if _valid_phone(sub) and sub not in _OWN_NUMBERS:
                result.value = sub
                result.candidate = sub
                result.reason = "spelled-words"
                return result
        result.rejected.append({"candidate": run_digits, "why": "invalid-format"})

    if digit_candidates:
        result.candidate = digit_candidates[0][0]
    return result


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

_NAME_STOP = {
    "and", "ho", "hun", "hu", "mero", "mera", "number", "phone", "call",
    "the", "a", "an", "is", "am", "from", "at", "in", "here", "sir", "madam",
    "i", "i'm", "i’m", "im", "we", "you", "my", "me", "please",
    "हो", "छ", "छु", "मेरो", "मेरा", "नम्बर", "फोन", "सम्पर्क", "जी",
}
# Branch words must not leak into a captured name.
_NAME_STOP |= {s.lower() for surfaces in _BRANCH_SURFACES.values() for s in surfaces}
_NAME_BAD = {
    "looking", "interested", "trying", "here", "going", "planning", "thinking",
    "moving", "sorry", "not", "just", "new", "currently", "also", "writing",
    "contacting", "asking", "considering", "joining", "coming", "sending",
}
_TOKEN = r"[A-Za-z][A-Za-z'’.\-]*|[\u0900-\u097F]+"
_NAME_CAP = rf"((?:{_TOKEN})(?:[ \t]+(?:{_TOKEN})){{0,2}})"

_NAME_PATTERNS = [
    re.compile(r"\b(?:my\s+name\s+is|name\s*[:\-])\s+" + _NAME_CAP, re.IGNORECASE),
    re.compile(r"\b(?:mero|mera)\s+(?:naam|nam)\s+" + _NAME_CAP, re.IGNORECASE),
    re.compile(r"\bnaam\s+" + _NAME_CAP + r"\s+ho\b", re.IGNORECASE),
    re.compile(r"\b(?:i\s+am|i'm|i’m)\s+" + _NAME_CAP, re.IGNORECASE),
    re.compile(r"मेरो\s+नाम\s+" + _NAME_CAP),
    re.compile(r"नाम\s+" + _NAME_CAP + r"\s+(?:हो|हुँ)"),
]


def _clean_name(raw: str) -> str | None:
    raw = raw.strip().strip(".,!?;:।\"'()[]")
    parts = []
    for tok in re.split(r"\s+", raw):
        tok = tok.strip(".,!?;:।\"'()[]")
        if not tok:
            continue
        low = tok.lower()
        if low in _NAME_STOP or low in _NAME_BAD:
            break
        if re.fullmatch(r"\d+", fold_digits(tok)):
            break
        parts.append(tok)
        if len(parts) >= 3:
            break
    if not parts:
        return None
    name = " ".join(parts).strip()
    if not name or name.lower() in _NAME_BAD:
        return None
    return name


def extract_name(message: str) -> tuple[str | None, str | None]:
    text = normalize(message)
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        captured = m.group(1)
        # Capitalisation guard for the ambiguous English "I'm <word>" pattern:
        # a gerund/lowercase word is almost never a name in this dataset.
        first = re.split(r"\s+", captured.strip())[0]
        if pat.pattern.startswith(r"\b(?:i\s+am") and first[:1].islower():
            continue
        name = _clean_name(captured)
        if name:
            return name, captured
    return None, None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

@dataclass
class LeadExtraction:
    fields: dict          # name / phone / preferred_branch (None where absent)
    diagnostics: dict

    def as_dict(self) -> dict:
        return {
            "name": self.fields.get("name"),
            "phone": self.fields.get("phone"),
            "preferred_branch": self.fields.get("preferred_branch"),
        }


def extract_leads(message: str) -> LeadExtraction:
    phone = extract_phone(message)
    name, name_raw = extract_name(message)
    branch, branch_raw = extract_branch(message)
    fields = {
        "name": name,
        "phone": phone.value,
        "preferred_branch": branch,
    }
    diagnostics = {
        "phone_reason": phone.reason,
        "phone_candidate": phone.candidate,
        "phone_rejected": phone.rejected,
        "name_raw": name_raw,
        "branch_raw": branch_raw,
        "has_devanagari": has_devanagari(message),
    }
    return LeadExtraction(fields=fields, diagnostics=diagnostics)
