"""Knowledge-base access: structured facts, grounding validation and retrieval.

Two things live here:

* ``FACTS`` - a small, typed extraction of the knowledge base that answer
  composition reads from. It is *not* a replacement for the KB: every numeric
  and time value in it is re-validated against the raw ``kb/*.md`` text by
  :func:`validate_facts`, so a typo here fails the build instead of shipping a
  hallucinated price.
* ``retrieve`` - a BM25 index over the raw KB, with a bilingual /
  romanised-Nepali concept lexicon used to expand queries. This is the piece
  that makes ``sauna thamel ma cha ki chhaina`` find the English amenities
  document.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .text import fold_digits, normalize

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "kb"

# ---------------------------------------------------------------------------
# Structured facts (provenance noted in comments)
# ---------------------------------------------------------------------------

FACTS = {
    "plans": {  # 04-membership-pricing.md
        "Basic": {"monthly": 3500, "3mo": 9500, "6mo": 17000, "12mo": 30000},
        "Plus": {"monthly": 5200, "3mo": 14000, "6mo": 25000, "12mo": 44000},
        "Premium": {"monthly": 8500, "3mo": 23000, "6mo": 42000, "12mo": 75000},
    },
    "registration_fee": 1000,          # waived on 12-month plans
    "day_pass": {"Thamel": 600, "Baluwatar": 600, "Jhamsikhel": 750},
    "locker_monthly": 800,
    "transfer_fee": 1500,
    "freeze_fee_monthly": 500,         # free on 6/12-month
    "jhamsikhel_premium_surcharge": 500,   # per month
    "jhamsikhel_premium_surcharge_12mo": 5500,
    "all_branch_addon": 1200,          # per month
    "discounts": {
        "student": "15% off Basic and Plus only; valid student ID re-checked every 6 months",
        "couple": "10% for two people at the same address on the same plan",
        "corporate_10_24": "15% off any plan",
        "corporate_25plus": "20% off any plan",
        "referral": "1 extra month free for the referrer; 10% off first payment for the new member",
    },
    "hours": {  # 03-opening-hours.md
        "Thamel": {"weekday": "05:00-21:30", "saturday": "06:00-20:00", "sunday": "07:00-19:00"},
        "Baluwatar": {"weekday": "05:00-21:30", "saturday": "06:00-20:00", "sunday": "closed"},
        "Jhamsikhel": {"weekday": "05:30-21:00", "saturday": "05:30-21:00", "sunday": "08:00-18:00"},
    },
    "last_entry_minutes": 45,
    "holidays_closed": ["first day of Dashain", "Laxmi Puja", "Nepali New Year"],
    "sauna": {"Thamel": False, "Baluwatar": True, "Jhamsikhel": True},  # Premium only
    "spin_studio": {"Baluwatar"},
    "rooftop_studio": {"Jhamsikhel"},
    "parking": {  # 20-parking.md
        "Thamel": "two-wheeler only, 6 slots, no car parking; paid lot on Amrit Marg ~4 min walk",
        "Baluwatar": "free car parking for 12 vehicles; unlimited two-wheeler",
        "Jhamsikhel": "paid street parking only",
    },
    "pt": {  # 11-personal-training.md
        "single": 1200, "pack10": 10000, "pack10_months": 4,
        "pack20": 18000, "pack20_months": 8, "session_minutes": 50,
        "premium_included_per_month": 2,
    },
    "trial": {  # 07-free-trial.md
        "book_hours_ahead": 24, "weekday_window": "10:00-16:00",
        "min_age": 16, "one_per_person_per_branch": True,
    },
    "freeze": {"max_days_per_year": 30, "min_days": 7, "request_days_ahead": 2},
    "refund": {"window_days": 60, "admin_pct": 15, "refund_days": "10-15 working days"},
    "age": {"full_membership": 16, "guardian_age": "14-15", "under": 14},
    "corporate": {"threshold": 25, "discount": "15% for 10-24, 20% for 25+",
                  "callback_days": 2},
    "women_hours": {  # 22-women-only-hours.md
        "Thamel": "11:00-13:00 every day, whole floor",
        "Jhamsikhel": "14:00-16:00 Sun/Tue/Thu, indoor studio only",
        "Baluwatar": "none",
    },
    "contact": {  # 25-contact.md
        "email": "support@pulsefitness.com.np",
        "landline": "01-4512300",
        "whatsapp": "9801122334",
        "sales": "sales@pulsefitness.com.np",
    },
    "locations": {  # 02-locations.md
        "Thamel": "Second floor, Chaksibari Marg, Thamel, above Himalayan Java (side stairs)",
        "Baluwatar": "Ground and first floor, Shantinagar Marg, Baluwatar, opposite the ward office",
        "Jhamsikhel": "Third floor and rooftop, Jhamsikhel Road, Lalitpur, next to Hermann Helmers bakery",
    },
    "classes_not_run": ["boxing", "MMA", "CrossFit", "aerial yoga",
                        "pilates reformer", "swimming"],
}

# Facts the composer derives by arithmetic rather than quoting verbatim. They
# are kept here so :func:`validate_facts` can check the *components* against the
# KB (the total itself never appears in the KB) and so the eval can recognise a
# derived total as supported rather than a hallucination.
DERIVED = {
    "jhamsikhel_premium_monthly": {
        "value": 9000,
        "components": [8500, 500],  # Premium monthly + Jhamsikhel surcharge
        "source": "04-membership-pricing.md",
    },
}


# ---------------------------------------------------------------------------
# Grounding validation: catch typos/inventions before they ship
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_docs() -> tuple[tuple[str, str], ...]:
    docs = []
    for p in sorted(KB_DIR.glob("*.md")):
        docs.append((p.name, p.read_text(encoding="utf-8")))
    return tuple(docs)


def _numeric_tokens(value) -> list[str]:
    out = []
    text = fold_digits(str(value))
    for m in re.finditer(r"\d[\d,]*(?:\.\d+)?|[\d:]+\s*-\s*[\d:]+", text):
        tok = m.group(0).replace(",", "").strip()
        out.append(tok)
    return out


def validate_facts() -> list[str]:
    """Return a list of fact values not found in the raw KB corpus.

    Numbers and HH:MM times are checked. This is deliberately conservative:
    if a value is not literally in the KB, we do not want to emit it.
    """
    corpus = normalize(" ".join(t for _, t in load_docs()))
    corpus_nofold = corpus
    corpus_fold = fold_digits(corpus)
    # KB writes prices with thousands separators ("3,500"); facts use 3500.
    corpus_fold_nocomma = re.sub(r"(?<=\d),(?=\d)", "", corpus_fold)
    corpus_nofold_nocomma = re.sub(r"(?<=\d),(?=\d)", "", corpus_nofold)
    problems: list[str] = []

    def walk(node, path=""):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif isinstance(node, (int, float, str)):
            for tok in _numeric_tokens(node):
                haystacks = (corpus_fold, corpus_nofold,
                             corpus_fold_nocomma, corpus_nofold_nocomma)
                if any(tok in h for h in haystacks):
                    continue
                # times like 05:00-21:30 are split; accept each half
                halves = re.split(r"\s*-\s*", tok)
                if all(any(h in hs for hs in haystacks) for h in halves):
                    continue
                problems.append(f"{path}={node!r} token {tok!r}")

    walk(FACTS)
    # Check the building blocks of derived facts, not their computed total.
    walk({name: spec["components"] for name, spec in DERIVED.items()})
    return problems


# ---------------------------------------------------------------------------
# Bilingual / romanised concept lexicon for query expansion
# ---------------------------------------------------------------------------
# Each concept maps to equivalent surface forms across English, Devanagari and
# romanised Nepali. When any surface form matches the query, all of the
# concept's forms are added to the query, which is what lets a romanised
# question retrieve the English (or Devanagari) document.

CONCEPTS: dict[str, list[str]] = {
    "price": ["price", "cost", "fee", "monthly", "month", "membership", "charge",
              "plan", "premium", "basic", "plus", "year", "yearly", "annual",
              "rupees", "npr", "rs", "parcha", "parchha", "parxa", "shulk",
              "mulya", "सदस्यता", "मूल्य", "शुल्क", "मासिक", "रुपैयाँ", "योजना",
              "पर्छ", "प्रिमियम", "बेसिक", "प्लस", "वर्ष"],
    "registration": ["registration", "दर्ता"],
    "discount": ["discount", "student", "couple", "chhut", "छुट", "विद्यार्थी", "जोडी"],
    "corporate": ["corporate", "company", "staff", "employees", "office",
                  "कर्मचारी", "कर्पोरेट", "कम्पनी"],
    "trial": ["trial", "free", "nishulka", "परीक्षण", "निःशुल्क"],
    "hours": ["hours", "open", "close", "opening", "khulcha", "khulchha", "baje",
              "samaya", "time", "खुल्ने", "समय", "बजे", "खुल्छ",
              "somabar", "sombar", "mangalbar", "budhabar", "bihibar",
              "sukrabar", "sanibar", "aaitabar", "aitabar", "weekday",
              "weekdays", "monday", "tuesday", "wednesday", "thursday",
              "friday", "saturday", "sunday",
              "सोमबार", "मङ्गलबार", "बुधबार", "बिहीबार", "शुक्रबार", "शनिबार",
              "आइतबार", "हरेक"],
    "sauna": ["sauna", "सौना"],
    "steam": ["steam", "cold plunge"],
    "pool": ["pool", "swimming", "swim", "पौडी"],
    "parking": ["parking", "car", "bike", "पार्किङ", "गाडी"],
    "payment": ["payment", "pay", "esewa", "khalti", "fonepay", "card", "cash",
                "tirna", "bhuktani", "भुक्तानी", "तिर्न", "इसेवा", "खल्ती", "नगद"],
    "instalment": ["instalment", "installment", "emi", "kista", "किस्ता", "किस्ताबन्दी"],
    "refund": ["refund", "cancel", "cancellation", "firta", "radd", "फिर्ता", "रद्द"],
    "freeze": ["freeze", "pause", "sthagit", "स्थगित"],
    "transfer": ["transfer", "hastantaran", "हस्तान्तरण"],
    "classes": ["class", "classes", "yoga", "hiit", "zumba", "spin", "strength",
                "boxing", "क्लास", "योग", "जुम्बा", "स्पिन", "बक्सिङ"],
    "schedule": ["schedule", "timetable", "time", "when", "baje", "समय", "बजे", "कहिले"],
    "pt": ["personal", "trainer", "training", "session", "pt", "व्यक्तिगत",
           "प्रशिक्षण", "सत्र"],
    "age": ["age", "years", "child", "kids", "son", "daughter", "guardian",
            "consent", "admission", "enrol", "enroll", "minimum", "14", "15",
            "उमेर", "वर्ष", "बालबालिका", "छोरा", "छोरी", "भर्ना", "अभिभावक"],
    "women": ["women", "ladies", "female", "mahila", "महिला"],
    "health": ["health", "pregnant", "injury", "physiotherapy", "physio", "doctor",
               "medical", "rehab", "गर्भवती", "चिकित्सक", "स्वास्थ्य", "घुँडा", "चोट"],
    "location": ["location", "branch", "branches", "where", "address", "kaha",
                 "shakha", "valley", "kathmandu", "pokhara", "chitwan",
                 "biratnagar", "thamel", "baluwatar", "jhamsikhel",
                 "शाखा", "कहाँ", "ठेगाना", "स्थान", "उपत्यका",
                 "थमेल", "बालुवाटार", "झम्सिखेल", "पोखरा"],
    "protein": ["protein", "supplement", "प्रोटिन", "सप्लिमेन्ट"],
    "wifi": ["wifi", "internet", "password", "वाइफाइ"],
    "equipment": ["equipment", "treadmill", "brand", "machine", "technogym",
                  "life fitness", "उपकरण", "ट्रेडमिल"],
    "dashain": ["dashain", "festival", "दशैं", "चाड", "पर्व"],
    "insurance": ["insurance", "beema", "बीमा", "दुर्घटना"],
    "contact": ["contact", "email", "whatsapp", "viber", "phone", "call",
                "सम्पर्क", "इमेल", "फोन"],
    "daypass": ["day pass", "daypass", "one day", "दिनको पास"],
    "amenities": ["amenities", "facilities", "locker", "shower", "changing",
                  "suvidha", "सुविधा", "लकर", "शावर"],
}

# A small hand-built topical index over the fixed 25-document KB: which
# document(s) each concept lives in. BM25 does the ranking; this only nudges
# the right document to the top when the query and the document are in
# different scripts (e.g. a Devanagari question about the English amenities
# table). It is a sitemap, not an answer.
CONCEPT_DOCS: dict[str, set[str]] = {
    "price": {"04-membership-pricing.md", "05-mulya-suchi-ne.md"},
    "registration": {"04-membership-pricing.md", "05-mulya-suchi-ne.md"},
    "discount": {"04-membership-pricing.md", "05-mulya-suchi-ne.md"},
    "corporate": {"24-referral-corporate.md"},
    "trial": {"07-free-trial.md", "08-nishulka-parikshan-ne.md"},
    "hours": {"03-opening-hours.md", "06-samaya-ne.md"},
    "sauna": {"19-amenities.md"},
    "steam": {"19-amenities.md"},
    "pool": {"01-about.md"},
    "parking": {"20-parking.md"},
    "payment": {"13-payment-methods.md", "14-bhuktani-ne.md"},
    "instalment": {"13-payment-methods.md", "14-bhuktani-ne.md"},
    "refund": {"16-cancellation-refund.md", "17-rad-ra-firta-ne.md"},
    "freeze": {"15-freeze-policy.md"},
    "transfer": {"18-membership-transfer.md"},
    "classes": {"09-group-classes.md", "10-class-schedule.md"},
    "schedule": {"10-class-schedule.md", "09-group-classes.md"},
    "pt": {"11-personal-training.md", "12-vyaktigat-prashikshan-ne.md"},
    "age": {"21-age-health-policy.md"},
    "women": {"22-women-only-hours.md", "23-mahila-samaya-ne.md"},
    "health": {"21-age-health-policy.md", "19-amenities.md"},
    "location": {"02-locations.md"},
    "protein": {"19-amenities.md"},
    "wifi": set(),
    "equipment": set(),
    "dashain": {"03-opening-hours.md"},
    "insurance": set(),
    "contact": {"25-contact.md"},
    "daypass": {"04-membership-pricing.md", "05-mulya-suchi-ne.md"},
    "amenities": {"19-amenities.md"},
}

_SURFACE_INDEX: dict[str, str] = {}
for _concept, _forms in CONCEPTS.items():
    for _f in _forms:
        _SURFACE_INDEX.setdefault(_f.lower(), _concept)

_WORD = re.compile(r"[A-Za-z]+|[\u0900-\u097F]+")

# Concepts that describe a broad topic and appear across many documents get a
# weaker routing nudge than a specific one ("sauna", "parking", "refund").
_BROAD_CONCEPTS = {
    "price", "registration", "discount", "location", "contact", "daypass",
    "amenities",
}
_DEVA_SUFFIXES = ("मा", "को", "का", "लाई", "बाट", "देखि", "सम्म", "ले", "की", "मै")


def _concepts_in(text: str) -> set[str]:
    found: set[str] = set()
    low = fold_digits(normalize(text)).lower()
    words = _WORD.findall(low)
    for w in words:
        if w in _SURFACE_INDEX:
            found.add(_SURFACE_INDEX[w])
            continue
        for suf in _DEVA_SUFFIXES:
            if w.endswith(suf) and w[:-len(suf)] in _SURFACE_INDEX:
                found.add(_SURFACE_INDEX[w[:-len(suf)]])
                break
    # also catch multi-word surfaces ("day pass", "life fitness")
    for surface, concept in _SURFACE_INDEX.items():
        if " " in surface and surface in low:
            found.add(concept)
    return found


def expand_query(query: str) -> tuple[list[str], list[str]]:
    """Return (query tokens, concepts found).

    Original query tokens are weighted 3x relative to expanded concept forms
    so a specific word the customer actually used (``sauna``) outranks the
    generic vocabulary the expansion adds (``plan``, ``membership``).
    """
    base = [t.lower() for t in _WORD.findall(fold_digits(normalize(query)))]
    concepts = _concepts_in(query)
    expanded = list(base) * 3
    for c in concepts:
        for form in CONCEPTS[c]:
            expanded.extend(_WORD.findall(form.lower()))
    return expanded, sorted(concepts)


# ---------------------------------------------------------------------------
# BM25 retrieval
# ---------------------------------------------------------------------------

_STEM = re.compile(r"(chha|cha|chhaina|chaina|huncha|hunna|garna|garnu|"
                   r"parcha|parchha|khulcha|khulchha|milcha|mildaina|"
                   r"baje|kati|kaha|kun)$")


def _tok(text: str) -> list[str]:
    toks = [t.lower() for t in _WORD.findall(fold_digits(normalize(text)))]
    out = []
    for t in toks:
        out.append(t)
        # cheap romanised inflection stripping so "parchha" ~ "parcha"
        stripped = _STEM.sub("", t)
        if stripped and stripped != t:
            out.append(stripped)
    return out


class BM25:
    def __init__(self, docs: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        self.names = [n for n, _ in docs]
        self.tfs: list[dict[str, int]] = []
        self.lengths: list[int] = []
        df: dict[str, int] = {}
        for _, text in docs:
            counts: dict[str, int] = {}
            toks = _tok(text)
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tfs.append(counts)
            self.lengths.append(len(toks))
            for t in counts:
                df[t] = df.get(t, 0) + 1
        self.N = len(docs)
        self.avgdl = sum(self.lengths) / max(1, self.N)
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, query_toks: list[str]) -> list[tuple[float, str]]:
        scores = []
        for i, name in enumerate(self.names):
            tf = self.tfs[i]
            dl = self.lengths[i]
            s = 0.0
            for q in query_toks:
                if q not in tf:
                    continue
                f = tf[q]
                idf = self.idf.get(q, 0.0)
                s += idf * (f * 2.5) / (f + 1.5 * (1 - 0.75 + 0.75 * dl / self.avgdl))
            scores.append((s, name))
        scores.sort(reverse=True)
        return scores


@lru_cache(maxsize=1)
def _index() -> BM25:
    return BM25(list(load_docs()))


@dataclass
class Retrieval:
    doc_ids: list[str]
    concepts: list[str]
    scores: dict[str, float]


def retrieve(query: str, k: int = 3) -> Retrieval:
    expanded, concepts = expand_query(query)
    ranked = dict((name, score) for score, name in _index().score(expanded))
    # Topical routing nudge.
    for name in _index().names:
        for c in concepts:
            if name in CONCEPT_DOCS.get(c, ()):
                ranked[name] += 8.0 if c in _BROAD_CONCEPTS else 30.0
    ordered = sorted(ranked.items(), key=lambda kv: -kv[1])
    top = [(s, n) for n, s in ordered if s > 0][:k]
    return Retrieval(
        doc_ids=[n for _, n in top],
        concepts=concepts,
        scores={n: round(s, 3) for s, n in top},
    )
