# NOTES

`pulsenp/` replaces `baseline.py` with a deterministic engine: **0 provider calls,
0 tokens, $0 per message**, and one command to prove it.

```bash
python eval.py                      # scores baseline (offline mock) + pulsenp
python eval.py --engine baseline --real   # fair keyed baseline, if you have a key
```

Outputs land in `results/` (`eval_summary.md`, `eval_report.json`, and the two
per-message `*_outputs.jsonl` files).

## Decisions, and where the model calls went

The insight is that this task is mostly **closed-set matching plus arithmetic over a
25-document KB**, not open-ended generation. Every step that can be done exactly,
I do exactly:

| Step | Baseline | Ours | Why |
|---|---|---|---|
| Lead extraction | 1 chat call, `temperature=0.7` | pure regex + digit/word folding | Phones and names are exact strings; sampling at 0.7 is how you get a *wrong* phone |
| Language / script | 1 chat call | Unicode block + function-word cues | Deterministic, instant, free |
| Retrieval | keyword-overlap chunks | BM25 + bilingual concept lexicon | One in-process index, built once |
| Answer | 1 chat call (~5k-token prompt) | templates assembled from validated `FACTS` | The KB is small and finite; the answer is a lookup, not a generation |
| Translate / shorten | up to 2 chat calls | 0 (compose directly in target script) | Writing the three variants once is cheaper than translating every turn |

The composer reads only `pulsenp/kb.py:FACTS`, and `validate_facts()` cross-checks
every number/time against the raw `kb/*.md` at startup — a bad edit fails loudly
instead of shipping a hallucinated price. `DERIVED` holds arithmetic totals (e.g.
Jhamsikhel Premium = 8,500 + 500 = 9,000) so the validator checks their components
rather than rejecting the sum.

Retrieval is BM25 over the raw documents, expanded by a hand-built lexicon that maps
English, Devanagari and romanised surfaces to the same concept ("sauna" ≡ "सौना").
That is what makes `sauna thamel ma cha ki chhaina?` land on `19-amenities.md` even
though the document is English. I verified it rather than assuming: retrieval
hit@3 is **1.00** and recall@3 is **0.94** on the labelled doc ids.

## What I deliberately did not use a model for (the numbers)

Same harness, same 60 messages:

| | Baseline | Ours |
|---|---:|---:|
| Provider calls / message | 4.00 (240 total) | **0** |
| Tokens / message | 1,280 (76,829 total) | **0** |
| Cost / message | ~$0.0056 (~$0.34 total) | **$0** |
| Lead name P / R | 0 / 0 | **1.0 / 1.0** |
| Lead phone P / R | 0 / 0 | **1.0 / 1.0**\* |
| Lead branch P / R | 0 / 0 | **1.0 / 1.0** |
| Groundedness (answers) | 0 | **1.0** |
| Correct-refusal rate | 0 | **1.0** |
| Script match | 0.67 | **1.0** |
| Reference token F1 | 0.001 | **0.78** |

\* after correcting the c009 label error below; raw-label phone recall is 0.875.

**Honesty about the baseline run.** I ran the baseline with `--mock` because no
provider key or SDK was available in this environment. Mock runs the real pipeline
and real call/token accounting, but its replies — and its *lead extraction* — are
placeholders (all-null JSON). So the baseline **quality** columns are a floor, not a
verdict: a keyed gpt-4o baseline would answer and extract better. The **cost/call**
columns are structural and real. `python eval.py --engine baseline --real` with a key
replaces the mock rows with a fair comparison; the harness does not change.

## The deliberate flaw in the labelled data

I did not assume a disagreement meant my code was wrong — I checked the KB, and
**c030 is mislabelled**. The customer asks how many days are left on membership
`PF-20481`; the label says `kb_answerable=true`, ships a specific reference answer
("42 days left"), and yet lists `kb_doc_ids: []`. The KB is a static policy
document and cannot know this; "42 days" is invented, and the empty doc list is the
label contradicting itself. Per the README's own definition ("account-specific"
belongs in the refused class) this should be `false`. I found it by diffing my
engine's `answerable` against the labels and inspecting every non-match: c030 was the
only false refusal, and the KB has no source for it.

Three more disagreements are data bugs in `reference_answer` / `expected_lead_fields`,
not in policy: **c009** labels an *order id* `7781920334` as a phone (it fails the
profile's 97/98 rule — capturing it is exactly the error the brief calls worst);
**c041** says Plus is 4,500 when the KB says 5,200; **c059** says all five days of
Dashain are closed when the KB closes only the first day. The harness scores **raw
labels** and a **corrected copy**, and lists the evidence (`KNOWN_LABEL_ISSUES`), so
the correction is auditable rather than hidden.

## Where this breaks

- **It is a lookup, not a reasoner.** Answers come from finite templates. A yes/no
  question phrased in a way the intent rules do not anticipate falls through to a
  refusal, or (if a lead was captured) an acknowledgement. That is safe but can be
  unhelpful.
- **The lexicon and templates are hand-maintained.** Adding a new facility or policy
  means editing `CONCEPTS`, `CONCEPT_DOCS` and a template. Fine for 25 documents;
  it will not scale to a thousand without help.
- **New KB gaps are only refused if recognised.** The `_GAP` cue lists are curated.
  An unanticipated out-of-scope question may be acknowledged instead of refused.
- **Groundedness 1.0 is by construction**, not independent proof: the composer can
  only emit validated facts. The metric is a regression guard (numeric claims vs KB,
  plus script-independent concept overlap with retrieved docs), not a truth oracle.
- **Baseline quality above is a mock floor**; no keyed baseline numbers are claimed.
- **Latency is not comparable offline.** Mock makes no network calls, so both look
  sub-millisecond; the real win is 0 network calls vs 4 round-trips.

## With another week

1. **A keyed baseline run + a validated judge.** Run `--real`, and check an LLM judge
   against ~40 human-labelled answer pairs before trusting it. Today every number is
   a deterministic string/set comparison, which is why it is reproducible.
2. **Local embeddings for retrieval** (CPU ONNX, zero provider calls) to replace the
   hand-built concept sitemap, keeping the per-message budget at 0.
3. **Learned intent routing** trained on synthetic pairs generated offline, so new
   phrasings do not need new regexes.
4. **Property-based tests** over phone formats (Devanagari, words, emoji, separators)
   and a sweep for false-positive phone capture, since precision is the priority.
5. **An escalation ladder**: try deterministic answer → local retrieval confidence →
   one model call only when confidence is low. That keeps the average far under 2.0
   while covering the long tail this version refuses.

The one-off indexing cost is zero provider calls (BM25 is built in-process at startup)
and only needs rebuilding when the KB changes — for this tenant, effectively never.
