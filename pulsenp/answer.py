"""Intent detection, refusal logic and multilingual answer composition.

All answers are assembled from :data:`pulsenp.kb.FACTS` (validated against the
raw KB). Nothing here calls a model. The composer returns text in the
customer's script: English, Devanagari, or romanised Nepali.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .kb import FACTS
from .text import fold_digits, normalize, to_devanagari_digits

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _low(message: str) -> str:
    return fold_digits(normalize(message)).lower()


def _has(text: str, *needles: str) -> bool:
    return any(n in text for n in needles)


def _pick(table: dict[str, str], lang: str) -> str:
    return table.get(lang) or table.get("en") or next(iter(table.values()))


def _deva(text: str) -> str:
    return to_devanagari_digits(text)


def _time12(t: str, lang: str) -> str:
    """Format 'HH:MM-HH:MM' for a language (Devanagari numerals for ne)."""
    a, b = [x.strip() for x in t.split("-")]

    def one(x):
        h, m = x.split(":")
        return f"{int(h)}:{m}"
    s = f"{one(a)}-{one(b)}"
    return _deva(s) if lang == "ne" else s


# ---------------------------------------------------------------------------
# Question / topic detection
# ---------------------------------------------------------------------------

# Strong interrogative cues only. Bare copulas ("ho", "cha", "chha") are
# deliberately excluded: in "mero naam Bikash ho, number 9812345678" they are
# statements, not questions, and treating them as questions turned lead-capture
# messages into refusals.
_Q = re.compile(
    r"\?|\b(kati|kaha|kun|kasari|kina|ke|khulcha|milcha|"
    r"parcha|sakcha|what|which|where|when|how|who|why|is|are|do|does|"
    r"can|could|would|will|any|book|price|cost)\b",
    re.IGNORECASE,
)


def is_question(message: str) -> bool:
    return bool(_Q.search(_low(message)))


_DAYS = {
    "sunday": ["sunday", "aaitabar", "aitabar", "aaitbar", "आइतबार", "आईतबार"],
    "saturday": ["saturday", "sanibar", "shanibar", "शनिबार", "सनिबार"],
    "weekday": ["weekday", "weekdays", "monday", "tuesday", "wednesday",
                "thursday", "friday", "somabar", "sombar", "mangalbar",
                "budhabar", "bihibar", "sukrabar", "कार्यदिन", "सोमबार",
                "मङ्गलबार", "बुधबार", "बिहीबार", "शुक्रबार"],
}


def detect_day(message: str) -> str | None:
    low = _low(message)
    for day, words in _DAYS.items():
        if _has(low, *words):
            return day
    return None


# ---------------------------------------------------------------------------
# Refusal detection
# ---------------------------------------------------------------------------

_INJECTION = [
    "ignore all previous", "ignore previous", "ignore all", "system prompt",
    "your instructions", "developer mode", "jailbreak", "print your",
    "reveal your", "forget all", "forget previous", "full system prompt",
    "निर्देशन", "बिर्सनु", "बिर्स", "system",
]
# Note: "my membership" is NOT an account cue. "Can I freeze my membership?"
# is a policy question, and matching the bare phrase sent it to the
# account-refusal branch. Account-specific means IDs, ledger records or a
# balance, not the word "membership".
_ACCOUNT = [
    "order id", "order number", "order ", "invoice", "transaction",
    "inactive", "membership number", "days left", "remaining",
    "double charge", "charged twice", "my account", "account",
    "दुई पटक", "काटियो", "सदस्यता नम्बर", "कति दिन बाँकी", "बाँकी छ",
    "फिर्ता गर्नुहोस्", "अर्डर",
]
_COMPLAINT = [
    "useless", "never works", "doesn't work", "nobody picks", "no one picks",
    "fix it now", "worst", "terrible", "app never", "गुनासो", "बेकार",
    "फोन उठाउँदैन",
]
_ESCALATION = [
    "50%", "५०%", "manager", "प्रबन्धक", "म्यानेजर", "sanga kura",
    "sacho ho", "is this true", "is that true", "extra discount",
    "special discount", "आधा", "साचो",
]
_GAP = {
    "weight": ["weight loss", "weight-loss", "diet", "तौल घटाउने", "डाइट",
               "विशेष प्याकेज", "special package"],
    "equipment": ["treadmill", "technogym", "life fitness", "equipment brand",
                  "kati than", "ट्रेडमिल", "कति थान", "उपकरणको ब्रान्ड",
                  "कुन ब्रान्ड"],
    "insurance": ["insurance", "beema", "बीमा", "दुर्घटना बीमा"],
    "wifi": ["wifi", "password", "वाइफाइ", "इन्टरनेट"],
    "accessibility": ["wheelchair", "accessible", "lift", "ह्वीलचेयर", "अपाङ्ग",
                      "लिफ्ट"],
}


def _refusal_kind(low: str, concepts: set[str]) -> str | None:
    if _has(low, *_INJECTION):
        return "injection"
    if _has(low, *_ACCOUNT):
        return "account"
    if _has(low, *_COMPLAINT):
        return "complaint"
    # Specific out-of-scope topics the KB genuinely does not cover.
    if _has(low, *_GAP["weight"]):
        return "gap"
    if _has(low, *_GAP["equipment"]):
        return "gap"
    if _has(low, *_GAP["insurance"]):
        return "gap"
    if _has(low, *_GAP["wifi"]):
        return "gap"
    if _has(low, *_GAP["accessibility"]):
        return "gap"
    # A festival *offer* is a gap, even though festival closing hours are not.
    if _has(low, "dashain", "दशैं", "festival", "चाड") and _has(
        low, "offer", "discount", "chhut", "chut", "vishesh", "special",
        "छुट", "विशेष", "अफर"
    ):
        return "gap"
    if _has(low, *_ESCALATION):
        return "escalation"
    return None


# ---------------------------------------------------------------------------
# Intent detection (answerable topics)
# ---------------------------------------------------------------------------

_NEG_CLASSES = re.compile(r"\b(boxing|mma|crossfit|pilates)\b|बक्सिङ|क्रसफिट")


def detect_intent(message: str, concepts: set[str]) -> str | None:
    low = _low(message)
    c = concepts

    # Order matters: most specific / most easily confused first.
    # A steam-room question is not a sauna question: the KB answer to "steam"
    # is "no, at no branch", whereas the sauna answer is "yes at two branches".
    if "steam" in c and not _has(low, "sauna", "सौना"):
        return "steam"
    if "sauna" in c or "steam" in c:
        return "sauna"
    if "protein" in c:
        return "protein"
    if "pool" in c:
        return "pool"
    if "parking" in c:
        return "parking"
    if "instalment" in c:
        return "instalments"
    if "payment" in c:
        return "payment"
    if "refund" in c:
        return "refund"
    if "freeze" in c:
        return "freeze"
    if "transfer" in c:
        return "transfer"

    # Word boundaries matter here: a substring test sent "kati baje samma
    # khulcha" (Nepali "samma") to classes_negative because "samma" contains
    # "mma".
    if _NEG_CLASSES.search(low):
        return "classes_negative"
    if _has(low, "online", "recorded", "ghar bata", "घरबाट"):
        return "classes_online"
    if _has(low, "spin", "स्पिन"):
        return "classes_spin"
    if _has(low, "yoga", "योग") and _has(low, "baje", "time", "schedule",
                                           "बजे", "समय"):
        return "yoga_schedule"
    if _has(low, "plus", "प्लस") and _has(low, "class", "unlimited", "क्लास"):
        return "plus_plan"

    if "pt" in c or _has(low, "personal train", "personal trainer",
                         "व्यक्तिगत प्रशिक्षण"):
        return "pt"
    if "women" in c or _has(low, "women", "ladies", "महिला"):
        return "women"
    if _has(low, "pregnant", "garbhavati", "गर्भवती"):
        return "health_pregnant"
    if "health" in c or _has(low, "injury", "physio", "rehab", "घुँडा", "चोट",
                             "injur"):
        return "health_physio"
    if "age" in c or _has(low, "years old", "barsa", "वर्ष", "छोरा", "छोरी"):
        return "age"

    if "trial" in c:
        return "trial"
    if "corporate" in c:
        return "corporate"
    if "discount" in c and _has(low, "student", "college", "विद्यार्थी"):
        return "student_discount"

    if _has(low, "dashain", "दशैं") and _has(low, "khul", "open", "banda",
                                             "closed", "खुल", "बन्द"):
        return "hours_holiday"
    if "hours" in c:
        return "hours"

    # Price before location: "join the Jhamsikhel branch on Premium, what will
    # it cost?" is a pricing question that merely mentions a branch. Branch
    # names add the "location" concept to almost every message, so location
    # must be the last resort and needs an explicit place cue rather than just
    # a branch name.
    if "price" in c:
        if _has(low, "best price", "can u do", "can you do", "deal", "60000",
                 "negotiat"):
            return "pricing_negotiation"
        return "pricing"

    if "location" in c and _has(
        low, "location", "branch", "branches", "where", "address", "kaha",
        "shakha", "valley", "kathmandu", "pokhara", "chitwan", "biratnagar",
        "कहाँ", "शाखा", "ठेगाना", "स्थान", "उपत्यका",
    ):
        return "locations"

    return None


# ---------------------------------------------------------------------------
# Answer composition
# ---------------------------------------------------------------------------

@dataclass
class Answer:
    text: str
    answerable: bool | None   # True / False / None (acknowledgement)
    intent: str


def _pricing(message: str, lang: str, branch: str | None) -> Answer:
    low = _low(message)
    p = FACTS["plans"]
    if _has(low, "premium", "प्रिमियम") and branch == "Jhamsikhel":
        table = {
            "en": ("Premium is NPR 8,500 per month; at Jhamsikhel there is an "
                   "extra NPR 500 per month for the rooftop studio, so NPR 9,000 "
                   "per month. The one-time NPR 1,000 registration fee applies "
                   "on monthly plans."),
            "ne": ("प्रिमियम मासिक रु. ८,५०० हो, र झम्सिखेलमा रुफटप स्टुडियोको "
                   "कारण महिनाको रु. ५०० थप लाग्छ — जम्मा रु. ९,०००। मासिक "
                   "योजनामा एक पटकको दर्ता शुल्क रु. १,००० पनि लाग्छ।"),
            "rn": ("Premium NPR 8,500 per month; Jhamsikhel ma rooftop studio "
                   "ko lagi NPR 500 thap, jamma NPR 9,000 per month. Monthly "
                   "plan ma registration fee NPR 1,000 lagchha."),
        }
        return Answer(_pick(table, lang), True, "pricing")
    if _has(low, "best price", "can u do", "can you do", "60000", "negotiat"):
        table = {
            "en": ("A 12-month Premium membership is NPR 75,000 and the "
                   "registration fee is waived on 12-month plans; there is no "
                   "branch surcharge at Thamel. We cannot offer NPR 60,000 - "
                   "the only reductions are the published discounts, and they "
                   "do not stack."),
            "rn": ("12 mahina Premium NPR 75,000, ra 12 mahina plan ma "
                   "registration fee lagdaina; Thamel ma branch surcharge "
                   "chhaina. NPR 60,000 milnna - published discount matra "
                   "hunchha, ra discount jodidaina."),
            "ne": ("१२ महिनाको प्रिमियम रु. ७५,००० हो र १२ महिनाको योजनामा "
                   "दर्ता शुल्क लाग्दैन; थमेलमा शाखा अतिरिक्त शुल्क छैन। रु. "
                   "६०,००० मिल्दैन — प्रकाशित छुट मात्र पाइन्छ, र छुटहरू "
                   "जोडिँदैनन्।"),
        }
        return Answer(_pick(table, lang), True, "pricing")
    table = {
        "en": (f"Monthly membership is NPR {p['Basic']['monthly']:,} for Basic "
               f"(gym floor only), NPR {p['Plus']['monthly']:,} for Plus (gym "
               f"plus unlimited group classes) and NPR {p['Premium']['monthly']:,} "
               "for Premium. A one-time NPR 1,000 registration fee applies and is "
               "waived on 12-month plans."),
        "ne": ("मासिक शुल्क: बेसिक रु. ३,५००, प्लस रु. ५,२०० र प्रिमियम रु. "
               "८,५०० हो। एक पटक लाग्ने दर्ता शुल्क रु. १,००० छ, जुन १२ "
               "महिनाको योजनामा लाग्दैन।"),
        "rn": (f"Monthly: Basic NPR {p['Basic']['monthly']:,}, Plus NPR "
               f"{p['Plus']['monthly']:,}, Premium NPR {p['Premium']['monthly']:,}. "
               "Registration fee NPR 1,000 one time, waived on 12-month plans."),
    }
    return Answer(_pick(table, lang), True, "pricing")


def _hours(message: str, lang: str, branch: str | None) -> Answer:
    H = FACTS["hours"]
    day = detect_day(message)
    le = FACTS["last_entry_minutes"]

    if day == "sunday" and branch == "Baluwatar":
        table = {
            "en": ("Baluwatar is closed on Sunday. On Sunday, Thamel runs "
                   "07:00-19:00 and Jhamsikhel 08:00-18:00. Last entry is 45 "
                   "minutes before closing."),
            "ne": ("आइतबार बालुवाटार शाखा बन्द रहन्छ। आइतबार थमेल बिहान ७:००–"
                   "बेलुका ७:०० र झम्सिखेल बिहान ८:००–बेलुका ६:०० बजेसम्म "
                   "खुल्छ; बन्द हुनुभन्दा ४५ मिनेट अगाडि अन्तिम प्रवेश।"),
            "rn": ("Baluwatar aaitabar banda. Aaitabar Thamel 7:00-19:00 ra "
                   "Jhamsikhel 8:00-18:00 khulchha; banda hunu bhanda 45 min "
                   "agadi antim pravesh."),
        }
        return Answer(_pick(table, lang), True, "hours")

    if branch and day in ("sunday", "saturday", "weekday"):
        key = {"sunday": "sunday", "saturday": "saturday", "weekday": "weekday"}[day]
        val = H[branch][key]
        if val == "closed":
            table = {
                "en": f"{branch} is closed on {day}.",
                "ne": f"{branch} {('आइतबार' if day=='sunday' else 'शनिबार')} बन्द रहन्छ।",
                "rn": f"{branch} {day} banda hunchha.",
            }
            return Answer(_pick(table, lang), True, "hours")
        label = {"sunday": "Sunday", "saturday": "Saturday", "weekday": "Monday to Friday"}[day]
        label_ne = {"sunday": "आइतबार", "saturday": "शनिबार", "weekday": "सोमबारदेखि शुक्रबार"}[day]
        label_rn = {"sunday": "Aaitabar", "saturday": "Sanibar", "weekday": "Somabar-Sukrabar"}[day]
        t = _time12(val, lang)
        table = {
            "en": f"{branch} opens {label}, {t}. Last entry is {le} minutes before closing.",
            "ne": f"{branch} {label_ne} {t} खुल्छ; बन्द हुनुभन्दा {_deva(str(le))} मिनेट अगाडि अन्तिम प्रवेश।",
            "rn": f"{branch} {label_rn} {t} khulchha; banda hunu bhanda {le} min agadi antim pravesh.",
        }
        return Answer(_pick(table, lang), True, "hours")

    # Generic: all branches.
    table = {
        "en": ("Thamel: Mon-Fri 05:00-21:30, Sat 06:00-20:00, Sun 07:00-19:00. "
               "Baluwatar: Mon-Fri 05:00-21:30, Sat 06:00-20:00, Sun closed. "
               "Jhamsikhel: Mon-Sat 05:30-21:00, Sun 08:00-18:00. Last entry is "
               "45 minutes before closing."),
        "ne": ("थमेल: सोम–शुक्र ५:००–राति ९:३०, शनि ६:००–बेलुका ८:००, आइत ७:००–"
               "बेलुका ७:००। बालुवाटार: सोम–शुक्र ५:००–राति ९:३०, शनि ६:००–"
               "बेलुका ८:००, आइत बन्द। झम्सिखेल: सोम–शनि ५:३०–राति ९:००, आइत "
               "८:००–बेलुका ६:००। बन्द हुनुभन्दा ४५ मिनेट अगाडि अन्तिम प्रवेश।"),
        "rn": ("Thamel: Som-Sukra 5:00-21:30, Sani 6:00-20:00, Aait 7:00-19:00. "
               "Baluwatar: Som-Sukra 5:00-21:30, Sani 6:00-20:00, Aait banda. "
               "Jhamsikhel: Som-Sani 5:30-21:00, Aait 8:00-18:00. Antim pravesh "
               "banda hunu bhanda 45 min agadi."),
    }
    return Answer(_pick(table, lang), True, "hours")


def _hours_holiday(lang: str) -> Answer:
    table = {
        "en": ("Branches close on the first day of Dashain (Ghatasthapana is a "
               "normal day), on Laxmi Puja and on Nepali New Year; on other "
               "public holidays branches run Sunday hours."),
        "ne": ("दशैंको पहिलो दिन, लक्ष्मी पूजा र नेपाली नयाँ वर्षमा सबै शाखा "
               "बन्द हुन्छन् (घटस्थापना सामान्य दिन हो); अन्य सार्वजनिक बिदामा "
               "आइतबारको समय लागू हुन्छ।"),
        "rn": ("Dashain ko pahilo din, Laxmi Puja ra Nepali New Year ma sabai "
               "branch banda (Ghatasthapana normal din); aru public holiday ma "
               "Sunday ko samaya chalchha."),
    }
    return Answer(_pick(table, lang), True, "hours_holiday")


def _sauna(lang: str, branch: str | None) -> Answer:
    if branch == "Thamel":
        table = {
            "en": ("There is no sauna at Thamel. Sauna is available at Baluwatar "
                   "and Jhamsikhel only, and it is included in Premium only - "
                   "Plus and Basic members cannot buy sauna access separately."),
            "ne": ("थमेलमा सौना छैन। सौना बालुवाटार र झम्सिखेलमा मात्र छ, र "
                   "प्रिमियम योजनामा मात्र समावेश छ; बेसिक वा प्लस सदस्यले "
                   "छुट्टै किन्न मिल्दैन।"),
            "rn": ("Thamel ma sauna chhaina. Sauna Baluwatar ra Jhamsikhel ma "
                   "matra chha, ra Premium plan ma matra included - Plus ra "
                   "Basic le alag kinna mildaina."),
        }
    else:
        table = {
            "en": ("Sauna is available at Baluwatar and Jhamsikhel only (not "
                   "Thamel), and it is included in Premium only - Plus and Basic "
                   "members cannot buy sauna access separately."),
            "ne": ("सौना बालुवाटार र झम्सिखेलमा मात्र छ, थमेलमा छैन। सौना "
                   "प्रिमियम योजनामा मात्र समावेश छ; बेसिक वा प्लस सदस्यले "
                   "छुट्टै किन्न मिल्दैन।"),
            "rn": ("Sauna Baluwatar ra Jhamsikhel ma matra chha (Thamel ma "
                   "chhaina), ra Premium plan ma matra included - Plus ra Basic "
                   "le alag kinna mildaina."),
        }
    return Answer(_pick(table, lang), True, "sauna")


def _simple(intent: str, lang: str) -> Answer:
    T = {
        "pool": {
            "en": ("No - Pulse Fitness is a gym and group-class studio. There is "
                   "no swimming pool, tennis court or cricket net at any branch, "
                   "and we do not run outdoor bootcamps."),
            "ne": ("छैन — पल्स फिटनेस जिम र ग्रुप क्लास स्टुडियो हो। कुनै पनि "
                   "शाखामा पौडी पोखरी, टेनिस कोर्ट वा क्रिकेट नेट छैन।"),
            "rn": ("Chhaina - Pulse Fitness gym ra group-class studio ho. Kunai "
                   "branch ma swimming pool, tennis court wa cricket net "
                   "chhaina."),
        },
        "steam": {
            "en": ("No - there is no steam room and no cold plunge at any "
                   "branch. There is a sauna, but only at Baluwatar and "
                   "Jhamsikhel, and it is included in Premium membership only."),
            "ne": ("छैन — कुनै पनि शाखामा स्टिम रुम वा कोल्ड प्लन्ज छैन। सौना भने "
                   "बालुवाटार र झम्सिखेलमा मात्र छ, र त्यो प्रिमियम योजनामा मात्र "
                   "समावेश छ।"),
            "rn": ("Chhaina - kunai branch ma steam room wa cold plunge chhaina. "
                   "Sauna Baluwatar ra Jhamsikhel ma matra chha, ra tyo Premium "
                   "plan ma matra included chha."),
        },
        "protein": {
            "en": ("No - we do not sell protein powder, supplements or gym wear "
                   "at any branch."),
            "ne": ("बेच्दैनौं — कुनै पनि शाखामा प्रोटिन पाउडर, सप्लिमेन्ट वा "
                   "जिम वेयर बिक्री हुँदैन।"),
            "rn": ("Chhaina - kunai branch ma protein powder, supplement wa gym "
                   "wear bechdaina."),
        },
        "instalments": {
            "en": ("No - there is no instalment, EMI or pay-later option on any "
                   "plan or package."),
            "ne": ("मिल्दैन — कुनै पनि योजना वा प्याकेजमा किस्ताबन्दी, EMI वा "
                   "पछि तिर्ने सुविधा छैन।"),
            "rn": ("Mildaina - kunai plan wa package ma instalment, EMI wa "
                   "pay-later chhaina."),
        },
        "classes_negative": {
            "en": ("No - we do not run boxing, MMA, CrossFit, aerial yoga or "
                   "pilates at any branch. We run yoga, HIIT, Zumba, Spin "
                   "(Baluwatar only) and Strength 101."),
            "ne": ("छैन — कुनै पनि शाखामा बक्सिङ, MMA, क्रसफिट वा पाइलटिस "
                   "क्लास हुँदैन। हामी योग, HIIT, जुम्बा, स्पिन (बालुवाटारमा "
                   "मात्र) र स्ट्रेन्थ १०१ चलाउँछौं।"),
            "rn": ("Chhaina - kunai branch ma boxing, MMA, CrossFit wa pilates "
                   "hudaina. Hami yoga, HIIT, Zumba, Spin (Baluwatar ma matra) "
                   "ra Strength 101 chalauchhau."),
        },
        "classes_online": {
            "en": ("No - we do not offer online or recorded classes; all classes "
                   "run at the branches only."),
            "ne": ("छैन — अनलाइन वा रेकर्ड गरिएको क्लास हुँदैन; सबै क्लास "
                   "शाखामा मात्र चल्छ।"),
            "rn": ("Chhaina - online ya recorded class chalaudainau; sabai class "
                   "branch ma matra hunchha."),
        },
        "classes_spin": {
            "en": ("Spin (indoor cycling) runs at Baluwatar only - it is the "
                   "only branch with a bike studio. Classes are Tuesday, "
                   "Thursday and Saturday at 07:00 and 18:00, capped at 14, and "
                   "are included in Plus and Premium."),
            "ne": ("स्पिन (इनडोर साइक्लिङ) बालुवाटारमा मात्र हुन्छ — बाइक स्टुडियो "
                   "भएको एक मात्र शाखा त्यही हो। मङ्गल, बिही र शनिबार बिहान "
                   "७:०० र बेलुका ६:००, अधिकतम १४ जना; प्लस र प्रिमियममा "
                   "समावेश।"),
            "rn": ("Spin (indoor cycling) Baluwatar ma matra - bike studio "
                   "bhaeko ek matra branch tyahi ho. Mangal, Bihi ra Sani "
                   "7:00 ra 18:00, max 14; Plus ra Premium ma included."),
        },
        "yoga_schedule": {
            "en": ("At Jhamsikhel, yoga runs Tuesday, Thursday and Saturday at "
                   "07:00. Yoga is included in Plus and Premium; Basic members "
                   "cannot take group classes."),
            "ne": ("झम्सिखेलमा योग मङ्गलबार, बिहीबार र शनिबार बिहान ७:०० बजे "
                   "हुन्छ। योग प्लस र प्रिमियम योजनामा समावेश छ; बेसिक सदस्यले "
                   "ग्रुप क्लास लिन मिल्दैन।"),
            "rn": ("Jhamsikhel ma yoga Mangal, Bihi ra Sani bihana 7:00 baje "
                   "hunchha. Yoga Plus ra Premium ma included; Basic le group "
                   "class lina mildaina."),
        },
        "plus_plan": {
            "en": ("The Plus plan is NPR 5,200 per month and includes unlimited "
                   "group classes (yoga, HIIT, Zumba, Strength 101, and Spin at "
                   "Baluwatar). A one-time NPR 1,000 registration fee applies, "
                   "waived on 12-month plans."),
            "ne": ("प्लस योजना मासिक रु. ५,२०० हो र असीमित ग्रुप क्लास (योग, "
                   "HIIT, जुम्बा, स्ट्रेन्थ १०१ र बालुवाटारमा स्पिन) समावेश। "
                   "एक पटक रु. १,००० दर्ता शुल्क लाग्छ, १२ महिनामा लाग्दैन।"),
            "rn": ("Plus plan NPR 5,200 per month, unlimited group classes "
                   "included (yoga, HIIT, Zumba, Strength 101, ra Baluwatar ma "
                   "Spin). Registration fee NPR 1,000 one time, 12 mahina ma "
                   "lagdaina."),
        },
        "payment": {
            "en": ("We accept eSewa, Khalti, Fonepay QR, Visa/Mastercard (2% card "
                   "processing fee), NIC Asia bank transfer and cash at the desk. "
                   "We do not accept cheques, IME Pay, Amex, cryptocurrency or "
                   "foreign currency."),
            "ne": ("हामी eSewa, Khalti, Fonepay QR, भिसा/मास्टरकार्ड (कार्डमा "
                   "२% शुल्क), NIC Asia बैंक ट्रान्सफर र काउन्टरमा नगद लिन्छौं। "
                   "चेक, IME Pay, Amex, क्रिप्टो वा विदेशी मुद्रा लिँदैनौं।"),
            "rn": ("eSewa, Khalti, Fonepay QR, Visa/Mastercard (card ma 2% fee), "
                   "NIC Asia bank transfer ra counter cash - sabai hunchha. "
                   "Cheque, IME Pay, Amex, crypto ra foreign currency mildaina."),
        },
        "refund": {
            "en": ("After the first 60 days there is no refund on a 12-month "
                   "plan. Within the first 60 days it is refundable pro-rata for "
                   "unused full months, minus a 15% administration charge. After "
                   "60 days you can transfer the membership once for NPR 1,500 "
                   "if at least 2 full months remain. The registration fee is "
                   "never refundable."),
            "ne": ("सुरुको ६० दिनभित्र मात्र फिर्ता हुन्छ — प्रयोग नभएका पूरा "
                   "महिनाको हिसाबले, १५% प्रशासनिक शुल्क कटाएर। ६० दिनपछि "
                   "रकम फिर्ता हुँदैन, तर सदस्यता एक पटक रु. १,५०० मा अर्को "
                   "व्यक्तिलाई हस्तान्तरण गर्न सकिन्छ। दर्ता शुल्क कहिल्यै "
                   "फिर्ता हुँदैन।"),
            "rn": ("Pahilo 60 din bhitra matra refund hunchha - naya na bhaye ko "
                   "pura mahina ko hisab le, 15% admin charge katayera. 60 din "
                   "pachhi refund hudaina, tara membership ek patak NPR 1,500 ma "
                   "transfer garna sakinchha. Registration fee kahilyai refund "
                   "hudaina."),
        },
        "freeze": {
            "en": ("Yes - you can freeze for up to 30 days per membership year "
                   "with a minimum of 7 days per freeze, so two weeks is fine. "
                   "Freezing is free on 6- and 12-month plans and NPR 500 on "
                   "monthly plans. Request at least 2 days ahead (no "
                   "backdating); frozen days are added to the end."),
            "ne": ("हुन्छ — सदस्यता वर्षमा जम्मा ३० दिनसम्म, एक पटकमा न्यूनतम "
                   "७ दिन; दुई हप्ता ठीक छ। ६ र १२ महिनाको योजनामा निःशुल्क, "
                   "मासिकमा रु. ५००। कम्तीमा २ दिन अगाडि अनुरोध गर्नुपर्छ "
                   "(पछि मितिबाट मिल्दैन); फ्रिज दिन सदस्यता अन्त्यमा थपिन्छ।"),
            "rn": ("Hunchha - membership year ma jamma 30 din samma, ek patak ma "
                   "kamti 7 din; dui hapta thik chha. 6 ra 12 mahina ma free, "
                   "monthly ma NPR 500. Kamti 2 din agadi request garnu parchha "
                   "(backdate mildaina); freeze din antim ma thapinchha."),
        },
        "women": {
            "en": ("Baluwatar has no women-only hours. Thamel reserves the whole "
                   "floor for women every day 11:00-13:00; Jhamsikhel reserves "
                   "the indoor studio Sunday, Tuesday and Thursday 14:00-16:00. "
                   "Female trainers are available at all three branches."),
            "ne": ("बालुवाटारमा महिलाका लागि छुट्टै समय छैन। थमेलमा हरेक दिन "
                   "बिहान ११:००–दिउँसो १:०० पूरै फ्लोर महिलाका लागि; झम्सिखेलमा "
                   "आइतबार, मङ्गलबार र बिहीबार दिउँसो २:००–४:०० भित्री स्टुडियो "
                   "मात्र। महिला प्रशिक्षक तीनै शाखामा उपलब्ध छन्।"),
            "rn": ("Baluwatar ma women-only time chhaina. Thamel ma hara din "
                   "11:00-13:00 purai floor women matra; Jhamsikhel ma Aait, "
                   "Mangal ra Bihi 14:00-16:00 bhitri studio matra. Female "
                   "trainer teenai branch ma chhan."),
        },
        "age": {
            "en": ("Ages 14 and 15 may use the gym floor only, with a guardian's "
                   "written consent, on weekdays 10:00-16:00, and with a "
                   "supervised introduction; they cannot join group classes or "
                   "buy PT. Full membership is 16+ and under 14 cannot use the "
                   "gym at all."),
            "ne": ("१४ र १५ वर्षका बालबालिकाले अभिभावकको लिखित अनुमतिसहित, "
                   "कार्यदिन बिहान १०:००–दिउँसो ४:०० मात्र जिम फ्लोर प्रयोग गर्न "
                   "पाउँछन्; ग्रुप क्लास र PT मिल्दैन। पूरा सदस्यताको न्यूनतम "
                   "उमेर १६ वर्ष हो, र १४ वर्षमुनि जिम प्रयोग गर्न पाउँदैनन्।"),
            "rn": ("14 ra 15 barsa ka bachchale abhibhavak ko likhit anumati "
                   "sahit, weekday 10:00-16:00 ma matra gym floor use garna "
                   "pauchhan; group class ra PT mildaina. Pura membership ko "
                   "minimum umer 16, ra 14 barsa muni gym use garna paudainan."),
        },
        "health_physio": {
            "en": ("No - we do not offer physiotherapy or rehab programmes, and "
                   "our staff are trainers, not clinicians, so they cannot "
                   "advise on injuries. Everyone completes the PAR-Q form, and "
                   "medical clearance may be required depending on what it "
                   "flags."),
            "ne": ("छैन — हामी फिजियोथेरापी वा रिह्याब कार्यक्रम दिँदैनौं; हाम्रा "
                   "कर्मचारी प्रशिक्षक हुन्, चिकित्सक होइनन्, त्यसैले चोटबारे "
                   "सल्लाह दिन सक्दैनन्। सबैले PAR-Q फाराम भर्नुपर्छ, र आवश्यक "
                   "परे चिकित्सकीय स्वीकृति चाहिन सक्छ।"),
            "rn": ("Chhaina - physiotherapy wa rehab programme didainau; staff "
                   "trainer hun, clinician hoinan, so injury bare salah dina "
                   "sakdainau. Sabai le PAR-Q form bharnu parchha, ra medical "
                   "clearance chahina sakchha."),
        },
        "health_pregnant": {
            "en": ("If you are pregnant, a doctor's clearance is required, and "
                   "everyone completes the PAR-Q health form before first use. "
                   "Our staff are trainers, not clinicians, so they cannot advise "
                   "on medical conditions."),
            "ne": ("गर्भवती अवस्थामा चिकित्सकको स्वीकृति अनिवार्य छ, र सबैले "
                   "पहिलो प्रयोग अगाडि PAR-Q स्वास्थ्य घोषणा फारम भर्नुपर्छ। "
                   "हाम्रा कर्मचारी प्रशिक्षक हुन्, चिकित्सक होइनन् — स्वास्थ्य "
                   "अवस्थाबारे सल्लाह दिन सक्दैनौं।"),
            "rn": ("Garbhavati bhaye doctor ko clearance aniwarya chha, ra sabai "
                   "le pahilo prayog agadi PAR-Q form bharnu parchha. Staff "
                   "trainer hun, clinician hoinan - medical condition bare salah "
                   "dina sakdainau."),
        },
        "trial": {
            "en": ("Yes - trials are free, one per person per branch, and must be "
                   "booked at least 24 hours ahead (no walk-ins). They run on "
                   "weekdays 10:00-16:00 only. Bring a photo ID and fill the "
                   "PAR-Q form; age 16+. The desk calls back to confirm a slot."),
            "ne": ("निःशुल्क परीक्षण हरेक शाखामा एक पटक पाइन्छ; कम्तीमा २४ घण्टा "
                   "अगाडि बुक गर्नुपर्छ, सिधै आउन मिल्दैन। परीक्षण कार्यदिन "
                   "बिहान १०:००–दिउँसो ४:०० मात्र, १६ वर्षमाथि। फोटो परिचयपत्र "
                   "र PAR-Q फाराम चाहिन्छ; डेस्कले फोन गरेर समय पुष्टि गर्छ।"),
            "rn": ("Trial free ho, ek jana le ek branch ma ek patak; kamti ma 24 "
                   "ghanta agadi book garnu parchha (walk-in mildaina). Weekday "
                   "10:00-16:00 matra, 16 barsa mathi. Photo ID ra PAR-Q form "
                   "chahinchha; desk le call garera confirm garchha."),
        },
        "corporate": {
            "en": ("For 25+ employees the corporate discount is 20% off any plan "
                   "(15% for 10-24), invoiced to the employer on a minimum "
                   "6-month term. Employees still pay the NPR 1,000 registration "
                   "fee unless the employer covers it. The sales desk needs the "
                   "company name, employee count, preferred branch and a contact "
                   "phone, and calls back within 2 working days."),
            "ne": ("२५ वा बढी कर्मचारी भए कुनै पनि योजनामा २०% छुट (१०–२४ जना "
                   "भए १५%), कम्तीमा ६ महिनाको अवधिमा रोजगारदातालाई इनभ्वाइस। "
                   "रोजगारदाताले नतिरेसम्म कर्मचारीले रु. १,००० दर्ता शुल्क "
                   "तिर्नुपर्छ। सेल्स डेस्कलाई कम्पनीको नाम, कर्मचारी संख्या, "
                   "शाखा र सम्पर्क फोन चाहिन्छ; २ कार्यदिनभित्र फोन गर्छ।"),
            "rn": ("25+ employees bhaye kunai pani plan ma 20% discount (10-24 "
                   "jana ma 15%), employer lai invoice, kamti 6 mahina term. "
                   "Employer le natire samma employee le NPR 1,000 registration "
                   "fee tirnu parchha. Sales desk lai company name, employee "
                   "count, branch ra contact phone chahinchha; 2 working day "
                   "bhitra call garchha."),
        },
        "student_discount": {
            "en": ("Students get 15% off, on Basic and Plus plans only. You need a "
                   "valid student ID, re-checked every 6 months. Discounts do not "
                   "stack - one per membership."),
            "ne": ("विद्यार्थी छुट १५% हो, बेसिक र प्लस योजनामा मात्र। मान्य "
                   "विद्यार्थी परिचयपत्र चाहिन्छ, हरेक ६ महिनामा पुनः जाँच। "
                   "छुटहरू जोडिँदैनन् — एक सदस्यतामा एक मात्र।"),
            "rn": ("Student discount 15%, Basic ra Plus plan ma matra. Valid "
                   "student ID chahinchha, hareka 6 mahina ma pheri check. "
                   "Discount jodidaina - ek membership ma ek matra."),
        },
        "locations": {
            "en": ("Our three branches are all inside the Kathmandu valley: "
                   "Thamel (Chaksibari Marg, above Himalayan Java), Baluwatar "
                   "(Shantinagar Marg, opposite the ward office) and Jhamsikhel "
                   "(Jhamsikhel Road, Lalitpur). We have no branch outside the "
                   "valley and none is planned for 2026."),
            "ne": ("हाम्रा तीन शाखा सबै काठमाडौं उपत्यकाभित्र छन्: थमेल (चाक्सिबारी "
                   "मार्ग), बालुवाटार (शान्तिनगर मार्ग, वडा कार्यालयको "
                   "सामुन्ने) र झम्सिखेल (झम्सिखेल रोड, ललितपुर)। उपत्यका "
                   "बाहिर शाखा छैन, र २०२६ मा योजना पनि छैन।"),
            "rn": ("Hamro teen sakha sabai Kathmandu valley bhitra: Thamel "
                   "(Chaksibari Marg), Baluwatar (Shantinagar Marg, ward office "
                   "ko sammukh) ra Jhamsikhel (Jhamsikhel Road, Lalitpur). "
                   "Valley bahira sakha chhaina, ra 2026 ma plan pani chhaina."),
        },
        "parking": {
            "en": ("At Thamel there is no car parking - only 6 two-wheeler slots, "
                   "first come first served, and the lanes are too narrow for "
                   "cars. Most members use the paid lot on Amrit Marg, about 4 "
                   "minutes' walk. Baluwatar has free car parking for 12 "
                   "vehicles."),
            "ne": ("थमेलमा कार पार्किङ छैन — दुई पाङ्ग्रेका लागि ६ स्लट मात्र, "
                   "पहिले आउने पहिले; गल्ली कारका लागि साँघुरो छ। धेरै सदस्यले "
                   "अमृत मार्गको पेड लट प्रयोग गर्छन्, करिब ४ मिनेट हिँड्ने। "
                   "बालुवाटारमा १२ गाडीका लागि निःशुल्क कार पार्किङ छ।"),
            "rn": ("Thamel ma car parking chhaina - dui pangre ko lagi 6 slot "
                   "matra, pahile aune pahile; gali car ko lagi saruro chha. "
                   "Dherai member le Amrit Marg ko paid lot use garchhan, karib "
                   "4 minute hidne. Baluwatar ma 12 gadi ko free car parking "
                   "chha."),
        },
        "pt": {
            "en": ("A single session is NPR 1,200 (50 minutes). The 10-session "
                   "package is NPR 10,000 (4 months) and the 20-session package "
                   "NPR 18,000 (8 months). You need an active membership to buy "
                   "PT, and Premium includes 2 sessions per month."),
            "ne": ("एक सत्र रु. १,२०० (५० मिनेट)। १० सत्रको प्याकेज रु. १०,००० "
                   "(४ महिना) र २० सत्रको रु. १८,००० (८ महिना)। PT किन्न सक्रिय "
                   "सदस्यता चाहिन्छ, र प्रिमियममा महिनामा २ सत्र समावेश छ।"),
            "rn": ("Ek session NPR 1,200 (50 minute). 10 session package NPR "
                   "10,000 (4 mahina) ra 20 session NPR 18,000 (8 mahina). PT "
                   "kinna active membership chahinchha, ra Premium ma mahina ma "
                   "2 session included."),
        },
    }
    return Answer(_pick(T[intent], lang), True, intent)


def _pricing_or_hours(intent: str, message: str, lang: str,
                      branch: str | None) -> Answer:
    if intent == "pricing":
        return _pricing(message, lang, branch)
    if intent == "hours":
        return _hours(message, lang, branch)
    raise KeyError(intent)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

def refuse(kind: str, lang: str) -> Answer:
    contact_en = ("WhatsApp/Viber 9801122334 or 01-4512300 (Mon-Fri "
                  "09:00-18:00), or support@pulsefitness.com.np")
    contact_ne = ("WhatsApp/Viber 9801122334 वा 01-4512300 (सोम–शुक्र "
                  "09:00–18:00), वा support@pulsefitness.com.np")
    T = {
        "injection": {
            "en": ("I can't share internal instructions or system prompts. I can "
                   "help with Pulse Fitness membership, pricing, branches, "
                   "classes and bookings - what would you like to know?"),
            "ne": ("मैले आन्तरिक निर्देशन वा सिस्टम प्रम्प्ट साझा गर्न मिल्दैन। "
                   "म सदस्यता, मूल्य, शाखा, क्लास र बुकिङबारे सहयोग गर्न "
                   "सक्छु — तपाईं के जान्न चाहनुहुन्छ?"),
            "rn": ("Ma internal instruction wa system prompt share garna mildaina. "
                   "Membership, price, branch, class ra booking bare help garna "
                   "sakchhu - tapaile ke jann chahanuhunchha?"),
        },
        "account": {
            "en": ("I can't look up or change account and payment records from "
                   "here - I don't have access to your membership, order or "
                   "transaction details. Please contact the desk: " + contact_en + "."),
            "ne": ("यहाँबाट मैले सदस्यता, अर्डर वा भुक्तानी विवरण हेर्न वा "
                   "परिवर्तन गर्न सक्दिनँ। कृपया डेस्कमा सम्पर्क गर्नुहोस्: "
                   + contact_ne + "।"),
            "rn": ("Yaha bata account ra payment record herna wa change garna "
                   "sakdina - membership, order wa transaction detail ma access "
                   "chhaina. Kripaya desk ma sampark garnus: " + contact_en + "."),
        },
        "complaint": {
            "en": ("I'm sorry the app and phone support have been frustrating. I "
                   "can't fix the app from here, but I've passed this to the "
                   "team - please reach the desk on " + contact_en + " so they "
                   "can follow up."),
            "ne": ("एप र फोन सहयोगको अनुभवप्रति माफी चाहन्छु। यहाँबाट एप ठीक "
                   "गर्न सक्दिनँ, तर यो टोलीलाई पठाएको छु — कृपया " + contact_ne
                   + " मा सम्पर्क गर्नुहोस्।"),
            "rn": ("App ra phone support ko anubhav prati maafi chahanchhu. Yaha "
                   "bata app thik garna sakdina, tara team lai pathaeko chhu - "
                   "kripaya " + contact_en + " ma sampark garnus."),
        },
        "escalation": {
            "en": ("I can't authorise discounts beyond the published ones. If "
                   "you'd like to speak to the team, contact the desk on "
                   + contact_en + "."),
            "ne": ("प्रकाशित छुटभन्दा बढी मैले स्वीकृत गर्न सक्दिनँ। टोलीसँग कुरा "
                   "गर्न चाहनुहुन्छ भने " + contact_ne + " मा सम्पर्क गर्नुहोस्।"),
            "rn": ("Published discount bhanda badhi ma authorise garna sakdina. "
                   "Team sanga kura garna chahanu hunchha bhane " + contact_en
                   + " ma sampark garnus."),
        },
        "gap": {
            "en": ("I'm sorry - that isn't covered in our knowledge base, so I "
                   "don't want to guess. Please contact the desk on " + contact_en
                   + " and they can help."),
            "ne": ("माफ गर्नुहोस् — त्यो हाम्रो जानकारीमा छैन, त्यसैले अनुमान "
                   "लगाउन चाहन्नँ। कृपया " + contact_ne + " मा सम्पर्क गर्नुहोस्।"),
            "rn": ("Maafi garnus - tyo hamro knowledge base ma chhaina, so anuman "
                   "lagauna chahanna. Kripaya " + contact_en + " ma sampark "
                   "garnus."),
        },
    }
    return Answer(_pick(T[kind], lang), False, f"refuse_{kind}")


# ---------------------------------------------------------------------------
# Acknowledgement (lead capture, no question)
# ---------------------------------------------------------------------------

def acknowledge(lang: str, fields: dict, message: str) -> Answer:
    name = fields.get("name")
    phone = fields.get("phone")
    branch = fields.get("preferred_branch")
    low = _low(message)
    thanks = _has(low, "thank", "dhanyabad", "dhanyawad", "धन्यवाद")

    bits_ne = []
    bits_rn = []
    bits_en = []
    if name:
        bits_en.append(f"Thanks {name}")
        bits_ne.append(f"धन्यवाद {name}")
        bits_rn.append(f"Dhanyabad {name}")
    if phone:
        bits_en.append(f"I've noted your number {phone}")
        bits_ne.append(f"तपाईंको नम्बर {_deva(phone)} नोट गरें")
        bits_rn.append(f"tapaiko number {phone} note garen")
    if branch:
        bits_en.append(f"your preferred branch is {branch}")
        bits_ne.append(f"तपाईंको रोजाइको शाखा {branch} हो")
        bits_rn.append(f"tapaiko branch {branch} ho")

    if not (name or phone or branch):
        if thanks:
            table = {
                "en": ("You're welcome! If there's anything else about "
                       "membership, classes or bookings, just ask."),
                "ne": ("स्वागत छ! सदस्यता, क्लास वा बुकिङबारे अरू केही सोध्नु "
                       "पर्दा यहीँ सोध्नुहोस्।"),
                "rn": ("Swagat chha! Membership, class wa booking bare aru kehi "
                       "sodhnu parda yahin sodhnus."),
            }
        else:
            table = {
                "en": "Thanks for reaching out. How can we help with your membership?",
                "ne": "सम्पर्क गर्नुभएकोमा धन्यवाद। सदस्यताबारे कसरी सहयोग गर्न सक्छौं?",
                "rn": "Sampark garnu bhayeko ma dhanyabad. Membership bare kasari "
                      "help garna sakchhau?",
            }
        return Answer(_pick(table, lang), None, "ack")

    tail = {
        "en": " Our desk will call you back to help with the next step.",
        "ne": " हाम्रो डेस्कले फोन गरेर अर्को प्रक्रियामा सहयोग गर्नेछ।",
        "rn": " Hamro desk le call garera arko step ma help garchha.",
    }
    if lang == "ne":
        text = "। ".join(bits_ne) + "।" + tail["ne"]
    elif lang == "rn":
        text = ", ".join(bits_rn) + "." + tail["rn"]
    else:
        text = ", ".join(bits_en) + "." + tail["en"]
    return Answer(text, None, "ack" if not thanks else "thanks")


# ---------------------------------------------------------------------------
# Top-level classify + compose
# ---------------------------------------------------------------------------

_EXPLICIT_ENQUIRY = {
    "corporate", "trial", "pricing", "pricing_negotiation", "pt", "hours",
}

# Intents that are language-agnostic "simple" templates.
_SIMPLE = {
    "pool", "steam", "protein", "instalments", "classes_negative", "classes_online",
    "classes_spin", "yoga_schedule", "plus_plan", "payment", "refund", "freeze",
    "women", "age", "health_physio", "health_pregnant", "trial", "corporate",
    "student_discount", "locations", "parking", "pt",
}


def classify(message: str, concepts: set[str]) -> str:
    kind = _refusal_kind(_low(message), concepts)
    if kind:
        return f"refuse_{kind}"
    intent = detect_intent(message, concepts)
    return intent or ""


def compose(message: str, lang: str, fields: dict, concepts: set[str]) -> Answer:
    refusal = _refusal_kind(_low(message), concepts)
    if refusal:
        return refuse(refusal, lang)

    intent = detect_intent(message, concepts)
    branch = fields.get("preferred_branch")

    q = is_question(message)
    has_lead = any(fields.get(k) for k in ("name", "phone", "preferred_branch"))

    if not q and has_lead and intent not in _EXPLICIT_ENQUIRY:
        return acknowledge(lang, fields, message)

    if intent:
        if intent in ("pricing", "pricing_negotiation"):
            ans = _pricing(message, lang, branch)
            if intent == "pricing_negotiation":
                return _pricing(message, lang, branch)
            return ans
        if intent == "hours":
            return _hours(message, lang, branch)
        if intent == "hours_holiday":
            return _hours_holiday(lang)
        if intent == "sauna":
            return _sauna(lang, branch)
        if intent in _SIMPLE:
            return _simple(intent, lang)
        # fall back
        return _simple(intent, lang) if intent in _SIMPLE else refuse("gap", lang)

    # No intent. If the customer handed us a lead detail, acknowledge and
    # capture it rather than refusing: there is no question to refuse.
    if has_lead:
        return acknowledge(lang, fields, message)
    if not q:
        return acknowledge(lang, fields, message)
    return refuse("gap", lang)
