"""Per-message orchestrator: NLU -> language -> retrieval -> composition.

Every step is deterministic and makes **zero** provider calls, so the token and
cost line for every step is exactly zero. What is not zero is wall-clock time,
which is attributed per step so the eval can say where the microseconds go.

The public surface mirrors ``baseline.handle_message`` closely enough that the
eval harness can run both engines over the same records:

    eng = Engine()
    out = eng.respond(history=[...], message="...")
    # -> {reply, lead_fields, detected_language, reply_language, intent,
    #     answerable, retrieved, retrieval_scores, steps, totals, latency_s}
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .answer import classify, compose
from .kb import retrieve, validate_facts
from .nlu import extract_leads
from .text import detect_lang_mode, reply_lang_for, script_of

# Approximate USD per 1M tokens for a mid-tier model, used only so the eval can
# express the (trivially zero) token spend as a (trivially zero) dollar figure.
# The engine itself never calls a provider; these constants document the price
# of the work it *deleted*.
ASSUMED_INPUT_USD_PER_MTOK = 2.50
ASSUMED_OUTPUT_USD_PER_MTOK = 10.00


@dataclass
class Step:
    name: str
    ms: float
    provider_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    input_chars: int = 0
    output_chars: int = 0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens / 1_000_000 * ASSUMED_INPUT_USD_PER_MTOK
            + self.output_tokens / 1_000_000 * ASSUMED_OUTPUT_USD_PER_MTOK
        )


@dataclass
class TurnResult:
    reply: str
    lead_fields: dict
    detected_language: str
    reply_language: str
    reply_script: str
    intent: str
    answerable: bool | None
    retrieved: list[str]
    retrieval_scores: dict
    concepts: list[str]
    steps: list[Step] = field(default_factory=list)
    latency_s: float = 0.0

    @property
    def provider_calls(self) -> int:
        return sum(s.provider_calls for s in self.steps)

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens for s in self.steps)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    def as_dict(self) -> dict:
        return {
            "reply": self.reply,
            "lead_fields": self.lead_fields,
            "detected_language": self.detected_language,
            "reply_language": self.reply_language,
            "reply_script": self.reply_script,
            "intent": self.intent,
            "answerable": self.answerable,
            "retrieved": self.retrieved,
            "retrieval_scores": self.retrieval_scores,
            "concepts": self.concepts,
            "provider_calls": self.provider_calls,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "latency_s": round(self.latency_s, 4),
            "steps": [
                {
                    "name": s.name,
                    "ms": round(s.ms, 4),
                    "provider_calls": s.provider_calls,
                    "input_tokens": s.input_tokens,
                    "output_tokens": s.output_tokens,
                    "input_chars": s.input_chars,
                    "output_chars": s.output_chars,
                    "cost_usd": round(s.cost_usd, 8),
                }
                for s in self.steps
            ],
        }


class Engine:
    """Zero-provider-call reply engine for Pulse Fitness Nepal."""

    def __init__(self) -> None:
        # :func:`validate_facts` cross-checks every number/time the composer can
        # emit against the raw KB. Running it on construction means a bad edit
        # fails loudly at startup rather than silently shipping a wrong price.
        self.fact_problems = validate_facts()

    def respond(self, history: list[dict] | None = None,
                message: str = "") -> dict:
        return self._respond(history or [], message).as_dict()

    def _respond(self, history: list[dict], message: str) -> TurnResult:
        steps: list[Step] = []
        t0 = time.perf_counter()

        # 1) Lead extraction (name / phone / branch).
        s = time.perf_counter()
        lead = extract_leads(message)
        steps.append(Step(
            "nlu", (time.perf_counter() - s) * 1000.0,
            input_chars=len(message),
            output_chars=len(str(lead.fields)),
        ))

        # 2) Language / script detection.
        s = time.perf_counter()
        mode = detect_lang_mode(message)
        lang = reply_lang_for(mode, message)
        steps.append(Step("language", (time.perf_counter() - s) * 1000.0,
                          input_chars=len(message)))

        # 3) Retrieval over the raw KB.
        s = time.perf_counter()
        ret = retrieve(message)
        steps.append(Step("retrieval", (time.perf_counter() - s) * 1000.0,
                          input_chars=len(message),
                          output_chars=len(" ".join(ret.doc_ids))))

        # 4) Intent classification + answer composition.
        s = time.perf_counter()
        concepts = set(ret.concepts)
        intent = classify(message, concepts)
        answer = compose(message, lang, lead.fields, concepts)
        steps.append(Step("compose", (time.perf_counter() - s) * 1000.0,
                          input_chars=len(message),
                          output_chars=len(answer.text)))

        return TurnResult(
            reply=answer.text,
            lead_fields=lead.fields,
            detected_language=mode,
            reply_language=lang,
            reply_script=script_of(answer.text),
            intent=answer.intent or intent,
            answerable=answer.answerable,
            retrieved=ret.doc_ids,
            retrieval_scores=ret.scores,
            concepts=ret.concepts,
            steps=steps,
            latency_s=time.perf_counter() - t0,
        )


_DEFAULT: Engine | None = None


def _engine() -> Engine:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Engine()
    return _DEFAULT


def respond(history: list[dict] | None = None, message: str = "") -> dict:
    """Module-level convenience wrapper used by ``pulsenp.respond``."""
    return _engine().respond(history, message)
