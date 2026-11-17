"""Optional escalation of low-confidence GLiFormer answers to an OpenAI-compatible LLM."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Self

import httpx

from .answers import confidence as dist_confidence
from .schemas import (
    Answer,
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    Question,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneRequest,
    SystemOneResponse,
)
from .state import serialize_state

log = logging.getLogger("jeff.escalation")

_SYSTEM_PROMPT = (
    "You are a precise classification engine. Analyze the input state and question, "
    "and respond with valid JSON matching the requested schema and nothing else."
)
_DEFAULT_MAX_CONCURRENT = 8
_MAX_OUTPUT_TOKENS = 256


class EscalationError(Exception):
    """Raised when an escalation response is malformed or violates the question schema."""


@dataclass
class EscalationStats:
    """Counters for escalation calls and fallbacks."""

    triggered: int = 0
    succeeded: int = 0
    fallbacks: int = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "triggered": self.triggered,
            "succeeded": self.succeeded,
            "fallbacks": self.fallbacks,
        }


def chat_completions_url(base_url: str) -> str:
    """Build the OpenAI-compatible ``/v1/chat/completions`` endpoint URL."""
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def _question_type(question_spec: Question | dict[str, Any]) -> str:
    if isinstance(question_spec, dict):
        qtype = question_spec.get("type")
        if not isinstance(qtype, str):
            raise TypeError("question_spec dict must include string 'type'")
        return qtype
    return question_spec.type


def _criteria_count(question_spec: Question | dict[str, Any]) -> int:
    if isinstance(question_spec, NoulQuestion):
        return 2
    if isinstance(question_spec, (ChoiceQuestion, ScoreQuestion)):
        return len(question_spec.criteria)
    qtype = _question_type(question_spec)
    if qtype == "noul":
        return 2
    criteria = question_spec.get("criteria")
    return len(criteria) if criteria is not None else 0


def answer_confidence(
    question_spec: Question | dict[str, Any],
    gliformer_result: Answer | dict[str, Any],
) -> float:
    """Return normalized confidence in ``[0.0, 1.0]`` for a GLiFormer answer.

    For ``choice`` and ``score`` questions, uses the answer's calibrated confidence
    (falling back to ``answers.confidence(probabilities)`` if absent). For ``noul``
    questions, computes the decision-boundary margin ``|2 * p - 1|`` in ``[0.0, 1.0]``.
    """
    qtype = _question_type(question_spec)
    if qtype == "noul":
        if isinstance(gliformer_result, dict):
            raw_noul = gliformer_result["noul"]
        elif isinstance(gliformer_result, NoulAnswer):
            raw_noul = gliformer_result.noul
        else:
            raise TypeError(f"expected NoulAnswer or dict for noul question, got {type(gliformer_result).__name__}")
        p = min(max(float(raw_noul), 0.0), 1.0)
        return round(abs(2.0 * p - 1.0), 4)

    if qtype in ("choice", "score"):
        if _criteria_count(question_spec) == 1:
            return 1.0
        if isinstance(gliformer_result, dict):
            raw_conf = gliformer_result.get("confidence")
            if raw_conf is not None:
                c = float(raw_conf)
            else:
                raw_probs = gliformer_result.get("probabilities")
                if isinstance(raw_probs, dict) and raw_probs:
                    c = dist_confidence([float(v) for v in raw_probs.values()])
                else:
                    c = 1.0
        elif isinstance(gliformer_result, (ChoiceAnswer, ScoreAnswer)):
            c = float(gliformer_result.confidence)
        else:
            raise TypeError(f"expected ChoiceAnswer/ScoreAnswer or dict, got {type(gliformer_result).__name__}")
        return min(max(c, 0.0), 1.0)

    raise TypeError(f"unsupported question type: {qtype!r}")


def needs_escalation(
    question_spec: Question | dict[str, Any],
    gliformer_result: Answer | dict[str, Any],
    threshold: float,
) -> bool:
    """Return True when GLiFormer's confidence/margin is strictly below ``threshold``."""
    if threshold <= 0.0:
        return False
    if _question_type(question_spec) in ("choice", "score") and _criteria_count(question_spec) <= 1:
        return False
    return answer_confidence(question_spec, gliformer_result) < threshold


def _build_question_prompt_and_schema(
    question_id: str,
    question_spec: Question,
    state_text: str,
) -> tuple[str, str, dict[str, Any]]:
    """Return ``(user_prompt, schema_name, json_schema)`` for the given question."""
    question_text = question_spec.instructions_text() or question_id

    if isinstance(question_spec, NoulQuestion):
        lines = [f"Input state:\n{state_text}", f"\nQuestion ({question_id}): {question_text}"]
        if (t := question_spec.criterion("true")) is not None:
            lines.append(f"Yes/True definition: {t}")
        if (f := question_spec.criterion("false")) is not None:
            lines.append(f"No/False definition: {f}")
        lines.append(
            "\nEstimate the probability from 0.0 (definitely no/false) to 1.0 (definitely yes/true).\n"
            'Return JSON only: {"noul": <number between 0.0 and 1.0>}'
        )
        schema = {
            "type": "object",
            "properties": {
                "noul": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["noul"],
            "additionalProperties": False,
        }
        return "\n".join(lines), "jeff_noul_answer", schema

    if isinstance(question_spec, ChoiceQuestion):
        options = question_spec.options()
        option_keys = [k for k, _ in options]
        opt_lines = [
            f"- {json.dumps(k, ensure_ascii=False)}: {desc}"
            if desc is not None
            else f"- {json.dumps(k, ensure_ascii=False)}"
            for k, desc in options
        ]
        user_prompt = (
            f"Input state:\n{state_text}\n\n"
            f"Question ({question_id}): {question_text}\n"
            f"Valid choices:\n" + "\n".join(opt_lines) + "\n\n"
            "Select exactly one option key from Valid choices and provide your confidence in [0.0, 1.0].\n"
            'Return JSON only: {"choice": "<exact option key>", "confidence": <number between 0.0 and 1.0>}'
        )
        schema = {
            "type": "object",
            "properties": {
                "choice": {"type": "string", "enum": option_keys},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["choice", "confidence"],
            "additionalProperties": False,
        }
        return user_prompt, "jeff_choice_answer", schema

    if isinstance(question_spec, ScoreQuestion):
        levels = question_spec.levels()
        max_level = len(levels) - 1
        level_lines = []
        for idx, (what, examples) in enumerate(levels):
            line = f"- {idx}: {what}"
            if examples:
                line += f" (examples: {'; '.join(examples)})"
            level_lines.append(line)
        user_prompt = (
            f"Input state:\n{state_text}\n\n"
            f"Question ({question_id}): {question_text}\n"
            f"Score levels (0 to {max_level}):\n" + "\n".join(level_lines) + "\n\n"
            f"Select the integer score level from 0 to {max_level} and provide your confidence in [0.0, 1.0].\n"
            'Return JSON only: {"score": <integer 0..'
            + str(max_level)
            + '>, "confidence": <number between 0.0 and 1.0>}'
        )
        schema = {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "minimum": 0, "maximum": max_level},
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["score", "confidence"],
            "additionalProperties": False,
        }
        return user_prompt, "jeff_score_answer", schema

    raise TypeError(f"unsupported question type: {type(question_spec).__name__}")


def build_escalation_payload(
    question_id: str,
    question_spec: Question,
    state_text: str,
    model: str,
) -> dict[str, Any]:
    """Build an OpenAI-compatible ``/v1/chat/completions`` request payload."""
    user_prompt, schema_name, schema = _build_question_prompt_and_schema(question_id, question_spec, state_text)
    return {
        "model": model,
        "temperature": 0.0,
        "max_tokens": _MAX_OUTPUT_TOKENS,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        },
    }


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("<think>"):
        end_think = text.find("</think>")
        if end_think != -1:
            text = text[end_think + len("</think>") :].strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EscalationError(f"invalid JSON in message content: {exc}") from exc
    if not isinstance(parsed, dict):
        raise EscalationError(f"expected JSON object, got {type(parsed).__name__}")
    return parsed


def _validate_unit_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EscalationError(f"{field_name!r} must be a number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise EscalationError(f"{field_name!r} must be in [0.0, 1.0], got {value!r}")
    return fval


def _peaked_distribution(n: int, best_idx: int, conf: float) -> list[float]:
    """Construct a valid probability vector of length ``n`` summing to 1.0 with confidence ``conf``."""
    if n == 1:
        return [1.0]
    p_max = 1.0 / n + conf * (1.0 - 1.0 / n)
    p_other = math.floor(((1.0 - p_max) / (n - 1)) * 10000) / 10000
    p_best = round(1.0 - p_other * (n - 1), 4)
    return [p_best if i == best_idx else p_other for i in range(n)]


def parse_escalation_content(question_spec: Question, content: str) -> Answer:
    """Parse and validate a raw assistant JSON content string into a jeff ``Answer``."""
    data = _parse_json_object(content)

    if isinstance(question_spec, NoulQuestion):
        if "noul" not in data:
            raise EscalationError("missing 'noul' field")
        val = _validate_unit_float(data["noul"], "noul")
        return NoulAnswer(noul=round(val, 4))

    if isinstance(question_spec, ChoiceQuestion):
        choice = data.get("choice")
        if not isinstance(choice, str):
            raise EscalationError(f"'choice' must be a string, got {type(choice).__name__}")
        option_keys = [k for k, _ in question_spec.options()]
        if choice not in option_keys:
            raise EscalationError(f"unknown choice {choice!r}; expected one of {option_keys}")
        raw_conf = data.get("confidence")
        conf = _validate_unit_float(raw_conf, "confidence") if raw_conf is not None else 1.0
        n = len(option_keys)
        if n == 1:
            conf = 1.0
        best_idx = option_keys.index(choice)
        dist = _peaked_distribution(n, best_idx, conf)
        return ChoiceAnswer(
            choice=choice,
            confidence=round(conf, 4),
            probabilities={k: p for k, p in zip(option_keys, dist)},
        )

    if isinstance(question_spec, ScoreQuestion):
        if "score" not in data:
            raise EscalationError("missing 'score' field")
        raw_score = data["score"]
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise EscalationError(f"'score' must be a number, got {type(raw_score).__name__}")
        score_val = float(raw_score)
        n = len(question_spec.criteria)
        max_level = float(n - 1)
        if not math.isfinite(score_val) or not 0.0 <= score_val <= max_level:
            raise EscalationError(f"'score' must be in [0, {max_level}], got {raw_score!r}")
        raw_conf = data.get("confidence")
        conf = _validate_unit_float(raw_conf, "confidence") if raw_conf is not None else 1.0
        if n == 1:
            conf = 1.0
            probs = {"0": 1.0}
        elif score_val.is_integer():
            dist = _peaked_distribution(n, round(score_val), conf)
            probs = {str(i): p for i, p in enumerate(dist)}
        else:
            lo = math.floor(score_val)
            hi = min(n - 1, lo + 1)
            p_hi = round(score_val - lo, 4)
            p_lo = round(1.0 - p_hi, 4)
            probs = {str(i): (p_hi if i == hi else (p_lo if i == lo else 0.0)) for i in range(n)}
        return ScoreAnswer(
            score=round(score_val, 4),
            confidence=round(conf, 4),
            legend=question_spec.legend(),
            probabilities=probs,
        )

    raise TypeError(f"unsupported question type: {type(question_spec).__name__}")


def parse_escalation_response(question_spec: Question, raw_payload: dict[str, Any]) -> Answer:
    """Extract assistant content from an OpenAI chat completion payload and parse it."""
    if not isinstance(raw_payload, dict):
        raise EscalationError(f"expected dict response payload, got {type(raw_payload).__name__}")
    choices = raw_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise EscalationError("missing or empty 'choices' in chat completion response")
    first = choices[0]
    if not isinstance(first, dict):
        raise EscalationError("invalid choice entry in chat completion response")
    message = first.get("message")
    if not isinstance(message, dict):
        raise EscalationError("missing 'message' in chat completion choice")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise EscalationError("missing or empty 'content' in chat completion message")
    return parse_escalation_content(question_spec, content)


class EscalationClient:
    """Async OpenAI-compatible client that escalates low-confidence answers with fallback."""

    def __init__(
        self,
        base_url: str,
        model: str = "qwen2.5-7b-instruct",
        threshold: float = 0.0,
        timeout_ms: int = 2500,
        *,
        state_format: str = "kv",
        max_concurrent: int = _DEFAULT_MAX_CONCURRENT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not base_url or not base_url.strip():
            raise ValueError("base_url must be non-empty")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold!r}")
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be > 0, got {timeout_ms!r}")
        self.base_url = base_url.strip().rstrip("/")
        self.endpoint_url = chat_completions_url(self.base_url)
        self.model = model
        self.threshold = threshold
        self.timeout_ms = timeout_ms
        self.state_format = state_format
        self.stats = EscalationStats()
        self._sem = asyncio.Semaphore(max(1, max_concurrent))
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_ms / 1000.0),
            transport=transport,
        )

    @property
    def is_active(self) -> bool:
        return bool(self.base_url) and self.threshold > 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def escalate_question(
        self,
        question_id: str,
        question_spec: Question,
        state_text: str,
        gliformer_answer: Answer,
    ) -> Answer:
        """Query the escalation model for one question, falling back to ``gliformer_answer`` on error."""
        self.stats.triggered += 1
        payload = build_escalation_payload(question_id, question_spec, state_text, self.model)
        try:
            async with self._sem:
                response = await self._client.post(self.endpoint_url, json=payload)
                response.raise_for_status()
            raw_payload = response.json()
            answer = parse_escalation_response(question_spec, raw_payload)
        except (httpx.HTTPError, EscalationError, ValueError) as exc:
            self.stats.fallbacks += 1
            log.warning("escalation failed for question %r, falling back to GLiFormer: %r", question_id, exc)
            return gliformer_answer
        self.stats.succeeded += 1
        return answer

    async def escalate_response(self, req: SystemOneRequest, resp: SystemOneResponse) -> SystemOneResponse:
        """Escalate only low-confidence questions in ``resp`` and return the merged response."""
        if not self.is_active:
            return resp
        candidates = [
            (qid, q, resp.answers[qid])
            for qid, q in req.questions.items()
            if qid in resp.answers and needs_escalation(q, resp.answers[qid], self.threshold)
        ]
        if not candidates:
            return resp
        state_text = serialize_state(req.state, self.state_format)
        escalated = await asyncio.gather(
            *(self.escalate_question(qid, q, state_text, ans) for qid, q, ans in candidates)
        )
        merged = dict(resp.answers)
        for (qid, _, _), new_ans in zip(candidates, escalated):
            merged[qid] = new_ans
        return SystemOneResponse(model=resp.model, answers=merged, usage=resp.usage)
