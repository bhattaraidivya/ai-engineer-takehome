# NOTES

`pulsenp/` replaces `baseline.py` with a deterministic engine: **0 provider calls,
0 tokens, $0 per message**. One command proves it:

```bash
python eval.py                            # baseline (offline mock) + pulsenp
python eval.py --engine baseline --real   # fair keyed baseline, if you have a key
```

Outputs land in `results/` (summary, report, and both per-message `*_outputs.jsonl`).

## Decisions, and where the model calls went

This task is mostly **closed-set matching plus arithmetic over a 25-document KB**, not
open-ended generation, so every step that can be exact is exact:

| Step | Baseline | Ours | Why |
|---|---|---|---|
| Lead extraction | 1 chat call, `temp=0.7` | regex + digit/word folding | Phones/names are exact strings; sampling at 0.7 is how you get a *wrong* phone |
| Language / script | 1 chat call | Unicode block + function words | Deterministic, instant, free |
| Retrieval | keyword overlap | BM25 + bilingual concept lexicon | One in-process index, built once |
| Answer | 1 chat call (~5k-token prompt) | templates from validated `FACTS` | The KB is finite; the answer is a lookup, not a generation |
| Translate / shorten | up to 2 chat calls | compose directly in target script | Writing three variants once beats translating every turn |

The composer reads only `pulsenp/kb.py:FACTS`; `validate_facts()` re-checks every
number/time against the raw `kb/*.md` at startup, so a bad edit fails loudly instead of
shipping a hallucinated price. `DERIVED` holds arithmetic totals (Jhamsikhel Premium =
8,500 + 500 = 9,000) and validates their components, not the sum.

BM25 is expanded by a hand-built lexicon mapping English, Devanagari and romanised
surfaces to one concept ("sauna" ≡ "सौना"), so `sauna thamel ma cha?` reaches the English
`19-amenities.md`. I measured it rather than assuming: retrieval hit@3 is **1.00**,
recall@3 **0.94** on the labelled doc ids.

## Numbers (same harness, 60 messages, raw labels)

| | Baseline | Ours |
|---|---:|---:|
| Provider calls / message | 4.00 (240) | **0** |
| Tokens / message | 1,280 (76,829) | **0** |
| Cost (total) | ~$0.336 | **$0** |
| Lead name / phone / branch P–R | 0 / 0 | **1.0 / 1.0**; phone recall 0.875 raw |
| Groundedness / correct-refusal / script | 0 / 0 / 0.67 | **1.0 / 1.0 / 1.0** |
| Reference token F1 | 0.001 | **0.78** |

**Honesty about the baseline run.** No provider key or SDK was available here, so the
baseline ran `--mock`: the real pipeline and real call/token accounting, but placeholder
replies *and* all-null lead extraction. Its **quality** rows are therefore a floor, not a
verdict; its **cost/call** rows are structural and real. `eval.py --engine baseline --real`
with a key replaces the mock rows without touching the harness.

## The deliberate flaw in the labelled data

I did not assume a disagreement meant my code was wrong — I checked the KB.
**c030 is mislabelled.** The customer asks how many days remain on membership `PF-20481`;
the label says `kb_answerable=true`, supplies a reference "42 days left", yet lists
`kb_doc_ids: []`. The KB is a static policy document and cannot know this; "42 days" is
invented and the empty doc list contradicts the label. Per the README's own definition
(account-specific ⇒ refused) this should be `false`. I found it by diffing my engine's
`answerable` against every label and inspecting each mismatch: c030 was the only false
refusal, and the KB has no source for it.

Three more are `reference_answer` / `expected_lead_fields` bugs, not policy: **c009**
labels an *order id* `7781920334` as a phone (it fails the 97/98 rule — capturing it is the
error the brief calls worst); **c041** says Plus is 4,500 when the KB says 5,200; **c059**
says all five Dashain days are closed when the KB closes only the first. The harness scores
**raw labels** and a **corrected copy**, with the evidence listed in `KNOWN_LABEL_ISSUES`,
so the correction is auditable, not hidden.

## Where this breaks

- **It is a lookup, not a reasoner.** Unanticipated phrasings fall through to a refusal, or
  (with a lead present) an acknowledgement — safe, but possibly unhelpful.
- **The lexicon and templates are hand-maintained.** Adding a facility means editing
  `CONCEPTS`, `CONCEPT_DOCS` and a template. Fine for 25 docs; not for a thousand.
- **New KB gaps are only refused if the cue lists recognise them.**
- **Groundedness 1.0 is by construction**, not independent proof — the composer can only
  emit validated facts. The metric is a regression guard, not a truth oracle.
- **No keyed baseline quality is claimed**; the comparison above is a mock floor.
- **Latency is not comparable offline** (mock makes no network calls); the real win is
  0 network round-trips vs 4.

## With another week

1. **Keyed baseline + a validated judge**: run `--real`, and check an LLM judge against
   ~40 human-labelled pairs before trusting it. Today every metric is a deterministic
   string/set comparison, which is why it is reproducible.
2. **Local CPU embeddings** for retrieval (zero provider calls) to replace the concept
   sitemap.
3. **Learned intent routing** from offline synthetic pairs, so new phrasings need no regex.
4. **Property-based tests** for phone formats (Devanagari, words, emoji, separators) with a
   false-positive sweep, since precision beats recall here.
5. **An escalation ladder**: deterministic → local confidence → one model call only when
   confidence is low, keeping the average far under 2.0 while covering the long tail.

One-off indexing is **zero provider calls** (BM25 built in-process at startup); rebuild
only when the KB changes — for this tenant, effectively never.
