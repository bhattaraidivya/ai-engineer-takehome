"""Text normalisation, script/language detection and small utilities.

Everything here is deterministic and provider-free on purpose: script
detection and phone parsing are cheap, exact problems that a model should
never be billed for.
"""

from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Unicode / digits
# ---------------------------------------------------------------------------

DEVANAGARI_DIGITS = "०१२३४५६७८९"
_ASCII_DIGITS = "0123456789"
_DEVA_TO_ASCII = {ord(d): a for d, a in zip(DEVANAGARI_DIGITS, _ASCII_DIGITS)}
_ASCII_TO_DEVA = {ord(a): d for d, a in zip(DEVANAGARI_DIGITS, _ASCII_DIGITS)}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def fold_digits(text: str) -> str:
    """Map Devanagari numerals to ASCII numerals."""
    return text.translate(_DEVA_TO_ASCII)


def to_devanagari_digits(text: str) -> str:
    return text.translate(_ASCII_TO_DEVA)


def normalize(text: str) -> str:
    """NFC-normalise and collapse whitespace. Keeps original case."""
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text or ""))


def has_latin(text: str) -> bool:
    return bool(LATIN_RE.search(text or ""))


def script_of(text: str) -> str:
    """Coarse script of a reply: 'devanagari' if it contains any Devanagari."""
    return "devanagari" if has_devanagari(text) else "latin"


# ---------------------------------------------------------------------------
# Romanised-Nepali cues
# ---------------------------------------------------------------------------

# Function words / inflections that are very common in romanised Nepali but
# rare or absent in English. Presence of several is a strong signal.
ROMAN_NEPALI_CUES = {
    "cha", "chha", "chhaina", "chaina", "ho", "hoina", "huncha", "hunna",
    "kati", "parcha", "parchha", "parxa", "kaha", "kata", "kun", "kuna",
    "baje", "khulcha", "khulchha", "banda", "garna", "garnu", "chahanchu",
    "chahanchhu", "tapai", "tapaiko", "mero", "mera", "hamro", "naam", "nam",
    "ma", "malai", "hunchha", "milcha", "mildaina", "milnna", "ra", "pani",
    "chha", "hola", "kina", "kasari", "kasto", "ramro", "sakcha", "dinu",
    "dinus", "garnus", "bhayo", "bhaeko", "aaja", "bholi", "hijo", "sakiyo",
    "paye", "linu", "liyeko", "bata", "samma", "dekhi", "agadi", "pachhi",
    "sanchai", "dhanyabad", "dhanyawad", "namaste", "kei", "kehi", "ke",
}

HERO_WORDS = {"hi", "hello", "hey", "dear", "sir", "madam"}


def detect_lang_mode(message: str) -> str:
    """Return one of en | ne_deva | ne_latin | mixed.

    Mirrors the dataset's own taxonomy closely enough for grouping and for
    choosing a reply script.
    """
    text = normalize(message)
    deva = has_devanagari(text)
    latin = has_latin(text)
    if deva:
        # Latin letters that are part of an id (e.g. "PF-20481") do not make a
        # Devanagari message "mixed"; only real Latin words do.
        latin_words = [w for w in re.findall(r"[A-Za-z]+", text) if len(w) >= 3]
        if latin and latin_words:
            return "mixed"
        return "ne_deva"
    if latin:
        tokens = re.findall(r"[a-zA-Z']+", text.lower())
        cues = sum(1 for t in tokens if t in ROMAN_NEPALI_CUES)
        # Two independent Nepali function words is a reliable signal; a single
        # one (e.g. "ma") is too noisy in English.
        if cues >= 2 or (cues >= 1 and len(tokens) <= 6 and cues / max(1, len(tokens)) >= 0.25):
            return "ne_latin"
        return "en"
    return "en"


def reply_lang_for(mode: str, message: str) -> str:
    """Which language to *write the reply in*.

    ne_deva -> devanagari; ne_latin/mixed -> romanised-or-english (latin);
    en -> english.
    """
    if mode == "ne_deva":
        return "ne"
    if mode == "ne_latin":
        return "rn"
    if mode == "mixed":
        # Code-switched: answer in the script with more content, but 'either'
        # is acceptable to the dataset. Romanised Latin is a safe default.
        return "rn" if has_latin(message) else "ne"
    return "en"


# ---------------------------------------------------------------------------
# Tokenisation + stopwords
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[a-zA-Z]+|[\u0900-\u097F]+")

EN_STOP = {
    "a", "an", "the", "is", "are", "am", "do", "does", "did", "have", "has",
    "had", "i", "you", "he", "she", "it", "we", "they", "my", "your", "our",
    "me", "us", "to", "of", "in", "on", "at", "for", "with", "and", "or",
    "but", "if", "so", "can", "could", "would", "will", "shall", "may",
    "there", "here", "what", "which", "who", "when", "where", "how", "why",
    "this", "that", "these", "those", "be", "been", "was", "were", "from",
    "about", "any", "some", "much", "many", "per", "please", "hi", "hello",
    "sir", "madam", "hey", "ok", "okay", "yes", "no", "not", "also", "just",
}

# Devanagari + romanised Nepali stopwords (questions particles etc.)
NE_STOP = {
    "म", "मेरो", "मेरा", "तपाईं", "तपाई", "हो", "छ", "छन्", "छैन", "छैनन्",
    "के", "कति", "कुन", "कहाँ", "कसरी", "किन", "र", "पनि", "मा", "को", "का",
    "लाई", "बाट", "देखि", "सम्म", "अगाडि", "पछि", "हुन्छ", "गर्न", "गर्नु",
    "चाहन्छु", "नमस्ते", "धन्यवाद", "होइन", "कृपया",
    "ma", "mero", "mera", "tapai", "tapaiko", "ho", "cha", "chha", "chhan",
    "chhaina", "chaina", "ke", "kati", "kun", "kaha", "kasari", "kina", "ra",
    "pani", "lai", "bata", "dekhi", "samma", "agadi", "pachhi", "huncha",
    "garna", "garnu", "chahanchu", "namaste", "dhanyabad", "hoina", "kripaya",
    "ho", "hola", "ta",
}

STOP = EN_STOP | NE_STOP


def tokens(text: str, keep_stop: bool = False) -> list[str]:
    toks = [t.lower() for t in TOKEN_RE.findall(fold_digits(normalize(text)))]
    if keep_stop:
        return toks
    return [t for t in toks if t not in STOP]


# ---------------------------------------------------------------------------
# Fuzzy match (Levenshtein, tiny) for romanisation noise
# ---------------------------------------------------------------------------

def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fuzzy_in(token: str, vocab: set[str], max_dist: int = 1) -> str | None:
    if token in vocab:
        return token
    if len(token) < 4:
        return None
    for v in vocab:
        if abs(len(v) - len(token)) <= max_dist and edit_distance(token, v) <= max_dist:
            return v
    return None
