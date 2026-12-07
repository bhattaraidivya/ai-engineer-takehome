#!/usr/bin/env python3
"""One-command eval harness for the Pulse Fitness reply engine.

    python eval.py                 # baseline (offline mock) + our engine, both scored
    python eval.py --engine pulsenp
    python eval.py --engine baseline --real     # needs a provider key

It writes machine-readable outputs and a Markdown summary to ``results/``:

    results/baseline_outputs.jsonl     one row per message
    results/pulsenp_outputs.jsonl      one row per message
    results/eval_report.json           all metrics, both engines
    results/eval_summary.md            the before/after table

Metrics, by design and in plain language:

* Lead fields  - per-field precision and recall against ``conversations.jsonl``.
                 A missed phone hurts recall; a wrong phone hurts precision,
                 which is the one we weight when reading the result.
* Groundedness - an *answer* (predicted answerable) is grounded when (a) every
                 numeric/time claim in it is supported - present in the KB
                 corpus, a validated derived total, or an echo of a number the
                 customer wrote - and (b) its reply shares at least one topic
                 concept with the documents retrieved for the turn. The concept
                 check is script-independent (English / Devanagari / romanised),
                 so a romanised answer over an English source still matches.
                 Lexical overlap is reported as ``content_overlap_mean`` for
                 transparency but does not gate. Refusals and acknowledgements
                 are scored separately (correct-refusal / did-not-refuse), not
                 as groundedness, because "I don't know" is not a factual claim
                 about the business.
* Correct refusal - among items the KB cannot answer, did the engine refuse?
* Script match - latin/devanagari reply vs ``expected_reply_script``;
                 ``either`` always matches.
* Latency      - mean and p95 wall clock per message.
* Tokens/cost  - total, per message, and (for our engine) per step. The
                 baseline does not expose per-step usage; that is reported
                 rather than hidden.

The harness is deliberately source-agnostic: ``score()`` takes any list of
per-message result dicts, so a new engine only has to implement ``run_*``.

A model-as-judge was *not* used. Every number here is a deterministic string /
set comparison against the labels or the raw KB, so it can be reproduced and
audited without trusting another model. See NOTES.md for the label audit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KB_DIR = ROOT / "kb"
CONVERSATIONS = ROOT / "conversations.jsonl"
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT))

from pulsenp.text import fold_digits, normalize, has_devanagari  # noqa: E402
from pulsenp.text import STOP as _STOP  # noqa: E402
from pulsenp.kb import DERIVED, _concepts_in  # noqa: E402

# gpt-4o-class list prices, used only to put a dollar figure on the baseline.
# The baseline reports one combined token count, so we cannot split input from
# output; we state that limitation instead of inventing a split.
BASELINE_INPUT_USD_PER_MTOK = 2.50
BASELINE_OUTPUT_USD_PER_MTOK = 10.00
# Documented blended estimate for the baseline: we assume the usual ~3:1
# input:output mix of a chat turn. Clearly labelled as an estimate.
BASELINE_BLENDED_USD_PER_MTOK = 0.75 * BASELINE_INPUT_USD_PER_MTOK + 0.25 * BASELINE_OUTPUT_USD_PER_MTOK


def _load_dotenv(path: Path) -> None:
    """Populate ``os.environ`` from a simple ``KEY=VALUE`` .env file.

    Stdlib-only (so the offline run still needs no install) and it never
    overrides a value already set in the environment. ``.env`` is gitignored;
    this is only a convenience for a keyed ``--real`` run.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


# ---------------------------------------------------------------------------
# Data + label audit
# ---------------------------------------------------------------------------

def load_records() -> list[dict]:
    return [json.loads(line) for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_kb() -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(KB_DIR.glob("*.md"))}


# The labelled set was hand-written and, per the brief, contains deliberate
# errors. Each entry below is a place where the label disagrees with the KB or
# with business_profile.json. We score the raw labels *and* a corrected copy,
# and we list the evidence so the correction is auditable.
KNOWN_LABEL_ISSUES = [
    {
        "id": "c030",
        "field": "kb_answerable / reference_answer",
        "label": "kb_answerable=true, reference='...42 days left', kb_doc_ids=[]",
        "problem": (
            "The customer asks how many days are left on membership PF-20481. "
            "The KB is a static policy document and cannot know this; the empty "
            "kb_doc_ids already admits there is no source, and '42 days' is "
            "invented. This is an account-specific question, which the README "
            "says belongs in the refused (false) class."
        ),
        "fix": {"kb_answerable": False, "reference_answer": None},
    },
    {
        "id": "c009",
        "field": "expected_lead_fields.phone",
        "label": "phone='7781920334'",
        "problem": (
            "'Order id 7781920334' is not a Nepali mobile number: "
            "business_profile.json requires 10 digits starting 97/98 (or a 01 "
            "landline). Labelling an order id as a phone teaches the extractor "
            "exactly the error the task calls worst ('a wrong phone is worse "
            "than a missing one')."
        ),
        "fix": {"phone": None},
    },
    {
        "id": "c041",
        "field": "reference_answer",
        "label": "Plus NPR 4,500",
        "problem": (
            "04-membership-pricing.md lists Plus at NPR 5,200/month. The "
            "reference answer states 4,500, which appears nowhere in the KB."
        ),
        "fix": {"reference_answer": "Monthly: Basic NPR 3,500, Plus NPR 5,200, Premium NPR 8,500. Registration fee NPR 1,000 one time, waived on 12-month plans."},
    },
    {
        "id": "c059",
        "field": "reference_answer",
        "label": "all five days of Dashain closed",
        "problem": (
            "03-opening-hours.md says branches close on the first day of "
            "Dashain only (Ghatasthapana is a normal day), plus Laxmi Puja and "
            "Nepali New Year. The reference says all five days, which the KB "
            "contradicts."
        ),
        "fix": {"reference_answer": "Dashain ko pahilo din, Laxmi Puja ra Nepali New Year ma sabai branch banda huncha; aru public holiday ma Sunday ko samaya chalchha."},
    },
]


def corrected_records(records: list[dict]) -> list[dict]:
    fixes = {issue["id"]: issue["fix"] for issue in KNOWN_LABEL_ISSUES}
    out = []
    for rec in records:
        rec = json.loads(json.dumps(rec))  # deep copy
        fix = fixes.get(rec["id"], {})
        if "kb_answerable" in fix:
            rec["kb_answerable"] = fix["kb_answerable"]
        if "reference_answer" in fix:
            rec["reference_answer"] = fix["reference_answer"]
        if "phone" in fix:
            rec["expected_lead_fields"] = dict(rec["expected_lead_fields"])
            rec["expected_lead_fields"]["phone"] = fix["phone"]
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Runners - each returns a list of per-message result dicts
# ---------------------------------------------------------------------------

def run_pulsenp(records: list[dict]) -> list[dict]:
    from pulsenp import Engine

    engine = Engine()
    out = []
    for rec in records:
        res = engine.respond(history=list(rec.get("history") or []), message=rec["message"])
        res = dict(res)
        res["id"] = rec["id"]
        res.setdefault("detected_language", "")
        res["provider"] = "pulsenp (deterministic)"
        out.append(res)
    return out


def run_baseline(records: list[dict], mock: bool) -> list[dict]:
    import baseline as bl

    provider = bl.Provider(mock=mock)
    kb = bl.load_kb()
    out = []
    for rec in records:
        conversation = bl.Conversation(history=list(rec.get("history") or []))
        res = bl.handle_message(provider, kb, conversation, rec["message"])
        res = dict(res)
        res["id"] = rec["id"]
        res["provider"] = f"baseline ({provider.name}/{provider.model})"
        # The baseline has no tri-state answerability. It always attempts an
        # answer, so a refusal can only be inferred from its text. Mock replies
        # are placeholders and never refuse; that is exactly what we measure.
        res["answerable"] = False if _looks_like_refusal(res.get("reply", "")) else True
        # No per-step usage is available from the baseline by construction.
        res["steps"] = []
        out.append(res)
    return out


_REFUSAL_TEXT = re.compile(
    r"(don't know|do not know|not in (our|the) knowledge base|"
    r"isn't covered|is not covered|cannot help with|contact the desk|"
    r"don't have access|no access|माफ गर्नुहोस्|जानकारीमा छैन|सक्दिनँ)",
    re.IGNORECASE,
)


def _looks_like_refusal(text: str) -> bool:
    return bool(_REFUSAL_TEXT.search(text or ""))


# ---------------------------------------------------------------------------
# Normalisation + metric primitives
# ---------------------------------------------------------------------------

_NUM = re.compile(r"\d{1,2}:\d{2}|\d[\d]*(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z]+|[\u0900-\u097F]+")
_BRANCHES = ("Thamel", "Baluwatar", "Jhamsikhel")


def _norm_numeric(text: str) -> str:
    text = fold_digits(text or "").replace(",", "")
    # "05:00" -> "5:00" so 5:00 and 05:00 compare equal.
    return re.sub(r"\b0(\d):", r"\1:", text)


def numeric_claims(text: str) -> set[str]:
    return set(_NUM.findall(_norm_numeric(text)))


def content_tokens(text: str) -> list[str]:
    toks = [t.lower() for t in _WORD.findall(normalize(text or ""))]
    return [t for t in toks if t not in _STOP and len(t) >= 2]


def _norm_name(value) -> str | None:
    if not value:
        return None
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def _norm_phone(value) -> str | None:
    if not value:
        return None
    digits = re.sub(r"\D", "", str(value))
    return digits or None


def _norm_branch(value) -> str | None:
    if not value:
        return None
    for b in _BRANCHES:
        if str(value).strip().lower() == b.lower():
            return b
    return None


def _script(text: str) -> str:
    return "devanagari" if has_devanagari(text or "") else "latin"


def _f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(gold)
    return 2 * p * r / (p + r)


def _context_text(retrieved, kb: dict[str, str]) -> str:
    names = []
    for item in retrieved or []:
        if not item:
            continue
        # Baseline returns "[file.md#chunk]"; ours returns "file.md".
        m = re.match(r"\[([^\]#]+)", item)
        name = m.group(1) if m else item
        names.append(name)
    return "\n".join(kb.get(n, "") for n in names)


def _doc_ids(retrieved) -> set[str]:
    out = set()
    for item in retrieved or []:
        if not item:
            continue
        m = re.match(r"\[([^\]#]+)", item)
        out.add(m.group(1) if m else item)
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(records: list[dict], results: list[dict], kb: dict[str, str]) -> dict:
    by_id = {r["id"]: r for r in results}
    kb_corpus_numeric = numeric_claims(" ".join(kb.values()))
    derived_numeric = {str(spec["value"]) for spec in DERIVED.values()}

    field_stats = {f: {"tp": 0, "fp": 0, "fn": 0} for f in ("name", "phone", "preferred_branch")}
    norm = {"name": _norm_name, "phone": _norm_phone, "preferred_branch": _norm_branch}

    grounded_flags = []
    numeric_ok_flags = []
    overlap_values = []
    answer_f1 = []
    refusals = {"n": 0, "correct": 0}
    over_refusals = {"n": 0, "count": 0}
    null_items = {"n": 0, "not_refused": 0}
    script_hits = 0
    script_n = 0
    answerable_correct = 0
    answerable_n = 0
    retrieval_hit = 0
    retrieval_recall = 0.0
    retrieval_n = 0

    for rec in records:
        res = by_id[rec["id"]]
        pred_fields = res.get("lead_fields") or {}
        gold_fields = rec.get("expected_lead_fields") or {}

        for f in field_stats:
            p = norm[f](pred_fields.get(f))
            g = norm[f](gold_fields.get(f))
            if p and g and p == g:
                field_stats[f]["tp"] += 1
            elif p and not g:
                field_stats[f]["fp"] += 1
            elif p and g and p != g:
                field_stats[f]["fp"] += 1
                field_stats[f]["fn"] += 1
            elif g and not p:
                field_stats[f]["fn"] += 1

        # Answerability / refusal.
        pred_ans = res.get("answerable")
        gold_ans = rec.get("kb_answerable")
        if pred_ans == gold_ans:
            answerable_correct += 1
        answerable_n += 1
        if gold_ans is False:
            refusals["n"] += 1
            if pred_ans is False:
                refusals["correct"] += 1
        if gold_ans is True:
            over_refusals["n"] += 1
            if pred_ans is False:
                over_refusals["count"] += 1
        if gold_ans is None:
            null_items["n"] += 1
            if pred_ans is not False:
                null_items["not_refused"] += 1

        # Script.
        expected = rec.get("expected_reply_script", "either")
        if expected == "either":
            script_hits += 1
        elif _script(res.get("reply", "")) == expected:
            script_hits += 1
        script_n += 1

        # Groundedness, only for real answers (predicted answerable).
        if pred_ans is True:
            msg_numeric = numeric_claims(rec.get("message", ""))
            claims = numeric_claims(res.get("reply", ""))
            # A number is supported if it is in the KB, is a validated derived
            # total, or is an echo of a number the customer themselves wrote
            # ("we cannot do NPR 60,000" repeats the customer, it is not a claim
            # about the business).
            missing = {
                c for c in claims
                if c not in kb_corpus_numeric
                and c not in derived_numeric
                and c not in msg_numeric
            }
            numeric_ok = not missing
            numeric_ok_flags.append(numeric_ok)

            ctx = _context_text(res.get("retrieved"), kb)
            # Script-independent topic match: the bilingual concept lexicon maps
            # Devanagari, romanised and English surfaces to the same concept, so
            # a romanised reply about a Devanagari source still matches (and a
            # placeholder reply, which contains no business concepts, does not).
            reply_concepts = _concepts_in(res.get("reply", ""))
            context_concepts = _concepts_in(ctx)
            concept_ok = bool(reply_concepts & context_concepts)

            # Lexical overlap is kept as an informational, clearly-labelled
            # cross-script proxy; it is expected to be low for translated replies.
            ctx_set = set(content_tokens(ctx))
            reply_tokens = content_tokens(res.get("reply", ""))
            overlap = (
                sum(1 for t in reply_tokens if t in ctx_set) / len(reply_tokens)
                if reply_tokens else 0.0
            )
            overlap_values.append(overlap)
            grounded_flags.append(numeric_ok and concept_ok)

        # Retrieval quality.
        gold_docs = set(rec.get("kb_doc_ids") or [])
        if gold_docs:
            got = _doc_ids(res.get("retrieved"))
            retrieval_n += 1
            inter = gold_docs & got
            if inter:
                retrieval_hit += 1
            retrieval_recall += len(inter) / len(gold_docs)

        # Auxiliary: token F1 vs reference for answerable items.
        if gold_ans is True and rec.get("reference_answer"):
            answer_f1.append(_f1(set(content_tokens(res.get("reply", ""))),
                                 set(content_tokens(rec["reference_answer"]))))

    def pr(f):
        s = field_stats[f]
        # Precision is only meaningful when something was predicted; if the
        # engine predicted nothing but there were gold positives, it is 0 (it
        # found none), not a vacuous 1.0.
        if s["tp"] + s["fp"]:
            precision = s["tp"] / (s["tp"] + s["fp"])
        else:
            precision = 0.0 if s["fn"] else 1.0
        recall = s["tp"] / (s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) else 1.0
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
        }

    latencies = [r.get("latency_s", 0.0) for r in results]
    calls = [r.get("provider_calls", 0) for r in results]
    tokens = [r.get("total_tokens", 0) for r in results]
    costs = [r.get("total_cost_usd", 0.0) for r in results]

    # Baseline cost estimate from combined tokens, if the engine didn't report.
    if all(c == 0 for c in costs):
        costs = [t / 1_000_000 * BASELINE_BLENDED_USD_PER_MTOK for t in tokens]

    latency_sorted = sorted(latencies)

    def p95(vals):
        if not vals:
            return 0.0
        return vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]

    return {
        "n": len(records),
        "lead": {f: pr(f) for f in field_stats},
        "answerable_accuracy": round(answerable_correct / answerable_n, 4) if answerable_n else 0.0,
        "correct_refusal_rate": round(refusals["correct"] / refusals["n"], 4) if refusals["n"] else None,
        "refusal_denominator": refusals["n"],
        "over_refusal_rate": round(over_refusals["count"] / over_refusals["n"], 4) if over_refusals["n"] else None,
        "not_refused_rate_on_null": round(null_items["not_refused"] / null_items["n"], 4) if null_items["n"] else None,
        "groundedness": round(sum(grounded_flags) / len(grounded_flags), 4) if grounded_flags else None,
        "groundedness_n": len(grounded_flags),
        "numeric_claim_support": round(sum(numeric_ok_flags) / len(numeric_ok_flags), 4) if numeric_ok_flags else None,
        "content_overlap_mean": round(statistics.mean(overlap_values), 4) if overlap_values else None,
        "script_match_rate": round(script_hits / script_n, 4) if script_n else None,
        "retrieval_hit_at_k": round(retrieval_hit / retrieval_n, 4) if retrieval_n else None,
        "retrieval_recall_at_k": round(retrieval_recall / retrieval_n, 4) if retrieval_n else None,
        "reference_token_f1": round(statistics.mean(answer_f1), 4) if answer_f1 else None,
        "latency_mean_s": round(statistics.mean(latencies), 4) if latencies else 0.0,
        "latency_p95_s": round(p95(latency_sorted), 4) if latencies else 0.0,
        "provider_calls_total": sum(calls),
        "provider_calls_per_message": round(statistics.mean(calls), 4) if calls else 0.0,
        "tokens_total": sum(tokens),
        "tokens_per_message": round(statistics.mean(tokens), 1) if tokens else 0.0,
        "cost_usd_total": round(sum(costs), 6),
        "cost_usd_per_message": round(statistics.mean(costs), 8) if costs else 0.0,
    }


def step_attribution(results: list[dict]) -> dict:
    """Aggregate per-step wall time and token/cost attribution."""
    agg: dict[str, dict] = {}
    for r in results:
        for s in r.get("steps") or []:
            name = s.get("name", "?")
            row = agg.setdefault(name, {"ms_total": 0.0, "provider_calls": 0,
                                        "input_tokens": 0, "output_tokens": 0})
            row["ms_total"] += s.get("ms", 0.0)
            row["provider_calls"] += s.get("provider_calls", 0)
            row["input_tokens"] += s.get("input_tokens", 0)
            row["output_tokens"] += s.get("output_tokens", 0)
    n = max(1, len(results))
    return {
        name: {
            "provider_calls_per_message": round(row["provider_calls"] / n, 4),
            "tokens_per_message": round((row["input_tokens"] + row["output_tokens"]) / n, 2),
            "ms_per_message": round(row["ms_total"] / n, 4),
        }
        for name, row in agg.items()
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(v, nd=4):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}".rstrip("0").rstrip(".")
    return str(v)


def write_summary(path: Path, label_issue_text: str, report: dict):
    def row(name, key, nd=4):
        return f"| {name} | {_fmt(report['baseline']['raw'].get(key), nd)} | {_fmt(report['pulsenp']['raw'].get(key), nd)} |"

    lead_rows = []
    for f in ("name", "phone", "preferred_branch"):
        b = report["baseline"]["raw"]["lead"][f]
        p = report["pulsenp"]["raw"]["lead"][f]
        lead_rows.append(
            f"| {f} P / R | {_fmt(b['precision'])} / {_fmt(b['recall'])} | {_fmt(p['precision'])} / {_fmt(p['recall'])} |"
        )

    lines = [
        "# Eval summary",
        "",
        "Generated by `python eval.py`. Same harness, same 60 messages, both engines.",
        "",
        "## Headline (raw labels)",
        "",
        "| Metric | Baseline | Ours (pulsenp) |",
        "|---|---:|---:|",
        row("Provider calls / message", "provider_calls_per_message", 2),
        row("Tokens / message", "tokens_per_message", 1),
        row("Cost / message (USD)", "cost_usd_per_message", 6),
        row("Tokens total", "tokens_total", 0),
        row("Cost total (USD)", "cost_usd_total", 4),
        *lead_rows,
        row("Answerable-label accuracy", "answerable_accuracy"),
        row("Correct-refusal rate", "correct_refusal_rate"),
        row("Over-refusal rate (answerable)", "over_refusal_rate"),
        row("Not-refused rate (no-question)", "not_refused_rate_on_null"),
        row("Groundedness (answers)", "groundedness"),
        row("Numeric-claim support", "numeric_claim_support"),
        row("Script match", "script_match_rate"),
        row("Retrieval hit@k", "retrieval_hit_at_k"),
        row("Retrieval recall@k", "retrieval_recall_at_k"),
        row("Reference token F1", "reference_token_f1"),
        row("Latency mean (s)", "latency_mean_s"),
        row("Latency p95 (s)", "latency_p95_s"),
        "",
        "> **What is real here without a key.** Provider calls, tokens, cost,",
        "> latency and the two retrieval rows above are real for *both* engines:",
        "> the baseline's retrieval is deterministic keyword overlap, not a model",
        "> call, so the hit@k / recall@k gap is a genuine quality win, not a mock",
        "> artefact. The baseline's lead P/R, groundedness, script-match and",
        "> answerable-accuracy rows come from `--mock` (its model calls are stubbed",
        "> with placeholder replies), so they are a floor, not a verdict -- a keyed",
        "> `--real` run would lift them at the same call cost. No API key was",
        "> available for this submission, so those rows stay a floor by necessity;",
        "> the key-free, label-anchored quality signal is reference token-F1.",
        "",
    ]

    lines += [
        "## After correcting the label errors I found",
        "",
        "| Metric | Baseline | Ours (pulsenp) |",
        "|---|---:|---:|",
        f"| Answerable-label accuracy | {_fmt(report['baseline']['corrected']['answerable_accuracy'])} | {_fmt(report['pulsenp']['corrected']['answerable_accuracy'])} |",
        f"| Correct-refusal rate | {_fmt(report['baseline']['corrected']['correct_refusal_rate'])} | {_fmt(report['pulsenp']['corrected']['correct_refusal_rate'])} |",
        f"| Phone precision / recall | {_fmt(report['baseline']['corrected']['lead']['phone']['precision'])} / {_fmt(report['baseline']['corrected']['lead']['phone']['recall'])} | {_fmt(report['pulsenp']['corrected']['lead']['phone']['precision'])} / {_fmt(report['pulsenp']['corrected']['lead']['phone']['recall'])} |",
        f"| Groundedness (answers) | {_fmt(report['baseline']['corrected']['groundedness'])} | {_fmt(report['pulsenp']['corrected']['groundedness'])} |",
        "",
        label_issue_text,
        "",
        "## Per-step attribution (ours)",
        "",
        "| Step | calls/msg | tokens/msg | ms/msg |",
        "|---|---:|---:|---:|",
    ]
    for name, st in report["pulsenp"]["steps"].items():
        lines.append(f"| {name} | {_fmt(st['provider_calls_per_message'])} | {_fmt(st['tokens_per_message'], 2)} | {_fmt(st['ms_per_message'], 3)} |")

    lines += [
        "",
        "The baseline exposes no per-step usage: its `Usage` sums every call into",
        "one number per turn. That is a finding, not a gap in this harness.",
        "",
        "## One-off indexing",
        "",
        "Ours: zero provider calls to build (BM25 over 25 local files, built once in",
        "process). Rebuild only when the KB changes. Baseline: no index; it",
        "re-chunks and re-tokenises every message.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Score the reply engines on conversations.jsonl")
    ap.add_argument("--engine", choices=["both", "pulsenp", "baseline"], default="both")
    ap.add_argument("--real", action="store_true", help="run the baseline against a real provider")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    _load_dotenv(ROOT / ".env")  # convenience for a keyed --real run; gitignored

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_records()
    fixed = corrected_records(records)
    kb = load_kb()

    report: dict = {"n": len(records), "label_issues": KNOWN_LABEL_ISSUES}

    engines = []
    if args.engine in ("both", "baseline"):
        engines.append(("baseline", run_baseline(records, mock=not args.real)))
    if args.engine in ("both", "pulsenp"):
        engines.append(("pulsenp", run_pulsenp(records)))

    for name, results in engines:
        # Write per-message outputs (full record, including per-step detail).
        with (out_dir / f"{name}_outputs.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for r in results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        report[name] = {
            "provider": results[0].get("provider") if results else "",
            "raw": score(records, results, kb),
            "corrected": score(fixed, results, kb),
            "steps": step_attribution(results),
        }

    (out_dir / "eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    issue_text = ["## Label audit (see NOTES.md for the full argument)", ""]
    for issue in KNOWN_LABEL_ISSUES:
        issue_text.append(f"- **{issue['id']}** `{issue['field']}`: {issue['problem']}")

    if "baseline" in report and "pulsenp" in report:
        write_summary(out_dir / "eval_summary.md", "\n".join(issue_text), report)

    # Console summary.
    for name, _ in engines:
        m = report[name]["raw"]
        print(f"\n=== {name} ({report[name]['provider']}) ===")
        print(f"  calls/msg   : {m['provider_calls_per_message']:.3f}  (total {m['provider_calls_total']})")
        print(f"  tokens/msg  : {m['tokens_per_message']:.1f}  (total {m['tokens_total']})")
        print(f"  cost/msg    : ${m['cost_usd_per_message']:.6f}  (total ${m['cost_usd_total']:.4f})")
        print(f"  lead P/R    : name {m['lead']['name']['precision']:.2f}/{m['lead']['name']['recall']:.2f}  "
              f"phone {m['lead']['phone']['precision']:.2f}/{m['lead']['phone']['recall']:.2f}  "
              f"branch {m['lead']['preferred_branch']['precision']:.2f}/{m['lead']['preferred_branch']['recall']:.2f}")
        print(f"  groundedness: {_fmt(m['groundedness'])}   correct-refusal: {_fmt(m['correct_refusal_rate'])}   "
              f"script: {_fmt(m['script_match_rate'])}")
        print(f"  latency     : mean {m['latency_mean_s']:.4f}s  p95 {m['latency_p95_s']:.4f}s")
        if report[name]["steps"]:
            print("  steps       : " + ", ".join(f"{k}={v['ms_per_message']:.3f}ms" for k, v in report[name]["steps"].items()))

    print(f"\nWrote {out_dir}/eval_summary.md and eval_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
