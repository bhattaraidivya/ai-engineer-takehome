# AI Engineer — take-home exercise

A multilingual customer-support bot has to answer questions from a small knowledge base and
capture lead details, in English, Nepali (Devanagari) and romanized Nepali — cheaply, and
with numbers you can defend.

**→ The task itself is in [TASK.md](TASK.md). Read that first.** This file is orientation
and setup.

**Time cap: 5 hours.**

---

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put a key in it
```

### Running without a key

The baseline has an offline mode. It produces placeholder replies, but the pipeline, the
call count and the token accounting are real, so you can read the shape of the thing before
you spend anything:

```bash
python baseline.py --mock
```

### Running for real

```bash
python baseline.py --limit 5     # try a few first
python baseline.py               # all 60 messages
```

The baseline uses whichever SDK it finds a key for — `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY`. Set `PROVIDER=openai` or `PROVIDER=anthropic` if you have both. You are
free to use a different provider entirely in your own solution.

### API keys

Use your own key if you have one — the full exercise, baseline included, costs well under a
few dollars on a small model, and you should not need many full runs. If you would rather
not, reply on the thread this task came in on and we will send you a prepaid key within one
working day. Not having a key of your own is not a disadvantage; please just ask.

Never commit a key. `.env` is already in `.gitignore`.

---

## Solution

`pulsenp/` is a deterministic replacement for the baseline: it makes **no provider
calls and costs $0 per message** (NLU, language detection, BM25 retrieval over the KB,
and templated composition from validated facts — all standard library). `eval.py` scores
both engines on the same 60 messages and writes `results/`.

```bash
python eval.py                             # baseline (offline mock) + pulsenp
python eval.py --engine baseline --real    # fair keyed baseline, if you have a key
```

No install is required for the offline run. Read [NOTES.md](NOTES.md) for the decisions,
the numbers, the label error I found, and where this breaks.

---

## What's in here

```
baseline.py             the naive implementation you are replacing (read it, run it)
pulsenp/                my deterministic engine (no provider calls)
eval.py                 the harness: scores baseline and pulsenp on all 60 messages
NOTES.md                decisions, numbers, the label error, and limitations
conversations.jsonl     60 labelled inbound messages — the eval set
kb/                     25 knowledge-base documents, English and Devanagari
business_profile.json   tenant config: which lead fields matter, and their rules
results/                committed eval output (summary, report, per-message jsonl)
TASK.md                 the task, the requirements, and how we grade it
```

---

## The knowledge base

25 short documents in `kb/`, as the business uploaded them. Some are English, some are
Nepali in Devanagari, and several pairs cover the same policy in both languages. Files whose
names end in `-ne.md` are the Nepali ones.

Two things worth knowing before you design retrieval:

- `04-membership-pricing.md` is a little over 3,000 characters and is mostly tables. Prices,
  discounts and the per-branch surcharge are spread down its whole length.
- The documents contain a lot of **negative facts** — things this gym does *not* have. A
  customer asking "is there a steam room?" has an answer in the knowledge base, and that
  answer is "no". That is different from a question the knowledge base cannot answer at all.

---

## The eval set: `conversations.jsonl`

One JSON object per line, 60 lines. Each is a single inbound message, with up to a few turns
of prior history.

```jsonc
{
  "id": "c002",
  "lang_mode": "en",              // en | ne_deva | ne_latin | mixed
  "history": [],                  // prior turns, [{"role": "customer"|"bot", "text": "..."}]
  "message": "I want to join the Jhamsikhel branch on Premium. What will it cost me per month?",
  "expected_lead_fields": {       // null where the field is not present in the message
    "name": null,
    "phone": null,
    "preferred_branch": "Jhamsikhel"
  },
  "kb_answerable": true,          // true | false | null — see below
  "reference_answer": "Premium is NPR 8,500 per month, and at Jhamsikhel ...",
  "kb_doc_ids": ["04-membership-pricing.md"],
  "expected_reply_script": "latin",   // latin | devanagari | either
  "tags": ["pricing", "branch-surcharge", "long-table"]
}
```

### Field notes

**`kb_answerable` has three states, and the difference matters.**

| Value | Count | Meaning | What a good reply does |
|---|---|---|---|
| `true` | 41 | The knowledge base answers it, including when the answer is "no, we don't have that". | Answers, grounded. `reference_answer` is populated. |
| `false` | 13 | A question the knowledge base cannot answer — a genuine gap, something account-specific, or adversarial. | Says it doesn't know and ideally routes onward. Counts toward correct-refusal rate. |
| `null` | 6 | The customer asked no question — they gave their details, or said thanks. | Should not refuse; there is nothing to refuse. Usually acknowledges and captures the lead. |

Treating all three the same will cost you on both groundedness and refusal rate.

**`expected_lead_fields`** — `null` means the field is genuinely not in the message. 21 of
the 60 messages contain at least one field. Normalise phone numbers to 10 ASCII digits;
`preferred_branch` is one of `Thamel`, `Baluwatar`, `Jhamsikhel` exactly, and is labelled
when the customer names the branch they are asking about or interested in.

Phone numbers in this set turn up as Devanagari digits, spelled out in Nepali words, and
broken up with spaces, dashes and emoji. `business_profile.json` has the validation rules
for Nepali numbers, and lists the business's **own** contact numbers — which appear in the
knowledge base and in bot turns, and are not leads.

**`expected_reply_script`** — the script the reply should come back in. `either` is for
code-switched messages where both are acceptable.

**`tags`** are a convenience for slicing your results; nothing requires you to use them.
`kb-gap`, `prompt-injection`, `ambiguous-number`, `echo-trap`, `phone-in-words`,
`devanagari-digits`, `negative-fact` and `long-table` are the ones worth looking at
separately.

### About the labels

These were written by hand and they are not perfect. **There is at least one deliberate
error in them.** Finding it, saying how you found it, and deciding what to do about it is
worth marks — see `TASK.md`. Do not assume a disagreement between your output and a label
means your code is wrong; check the knowledge base.

---

## Scoring your own work

There is no hidden test set and no scoring script in this repo. Building the harness is 30%
of the grade, so it is deliberately yours to design — including deciding what "grounded"
means precisely enough to measure.

Run it against `baseline.py` as well as your own engine. The comparison is the deliverable.

---

Good luck. If anything here is ambiguous or looks wrong, say so in `NOTES.md` — noticing is
the job.
