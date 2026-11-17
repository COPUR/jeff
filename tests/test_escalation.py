"""Tests for optional OpenAI-compatible Qwen / LM Studio escalation."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from jeff.core import Engine, ScoredText, SystemOneRequest
from jeff.core.escalation import (
    EscalationClient,
    answer_confidence,
    build_escalation_payload,
    needs_escalation,
    parse_escalation_response,
)
from jeff.core.schemas import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
)
from jeff.server.app import create_app
from jeff.server.config import Settings
from tests.fixtures import CHOICE_REQ, SCORE_REQ


class StaticScoreBackend:
    name = "static-fake"

    def __init__(self, scores_by_key: dict[str, list[float]]):
        self.scores_by_key = scores_by_key

    def score(self, texts, groups):
        return [ScoredText(scores={g.key: self.scores_by_key[g.key] for g in gs}, input_tokens=20) for gs in groups]


def _chat_completion(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def test_escalation_settings_defaults_and_validation(monkeypatch):
    for var in (
        "JEFF_ESCALATION_URL",
        "JEFF_ESCALATION_MODEL",
        "JEFF_ESCALATION_THRESHOLD",
        "JEFF_ESCALATION_TIMEOUT_MS",
    ):
        monkeypatch.delenv(var, raising=False)

    default_cfg = Settings()
    assert default_cfg.escalation_url is None
    assert default_cfg.escalation_model == "qwen2.5-7b-instruct"
    assert default_cfg.escalation_threshold == 0.0
    assert default_cfg.escalation_timeout_ms == 2500
    assert default_cfg.escalation_enabled is False

    monkeypatch.setenv("JEFF_ESCALATION_URL", "http://127.0.0.1:1234/")
    monkeypatch.setenv("JEFF_ESCALATION_MODEL", "qwen2.5-14b-instruct")
    monkeypatch.setenv("JEFF_ESCALATION_THRESHOLD", "0.65")
    monkeypatch.setenv("JEFF_ESCALATION_TIMEOUT_MS", "1800")

    env_cfg = Settings()
    assert env_cfg.escalation_url == "http://127.0.0.1:1234"
    assert env_cfg.escalation_model == "qwen2.5-14b-instruct"
    assert env_cfg.escalation_threshold == 0.65
    assert env_cfg.escalation_timeout_ms == 1800
    assert env_cfg.escalation_enabled is True

    # URL set with threshold=0.0 stays inactive; threshold>0 without URL stays inactive.
    assert Settings(escalation_url="http://127.0.0.1:1234", escalation_threshold=0.0).escalation_enabled is False
    assert Settings(escalation_url="", escalation_threshold=0.5).escalation_enabled is False

    with pytest.raises(ValueError):
        Settings(escalation_threshold=-0.1)
    with pytest.raises(ValueError):
        Settings(escalation_threshold=1.1)
    with pytest.raises(ValueError):
        Settings(escalation_timeout_ms=0)
    with pytest.raises(ValueError):
        Settings(escalation_url="ftp://127.0.0.1:1234")


def test_needs_escalation_threshold_gating():
    choice_q = ChoiceQuestion(type="choice", instructions="Route?", criteria={"billing": None, "tech": None})
    single_choice_q = ChoiceQuestion(type="choice", instructions="Only?", criteria={"only": None})
    score_q = ScoreQuestion(type="score", instructions="Severity?", criteria=["low", "med", "high"])
    single_score_q = ScoreQuestion(type="score", instructions="One?", criteria=["only"])
    noul_q = NoulQuestion(type="noul", instructions="Is refund requested?")

    high_choice = ChoiceAnswer(choice="billing", confidence=0.85, probabilities={"billing": 0.925, "tech": 0.075})
    low_choice = ChoiceAnswer(choice="billing", confidence=0.30, probabilities={"billing": 0.65, "tech": 0.35})
    boundary_choice = ChoiceAnswer(choice="billing", confidence=0.60, probabilities={"billing": 0.80, "tech": 0.20})

    # Disabled threshold never escalates.
    assert (
        needs_escalation(
            choice_q, ChoiceAnswer(choice="billing", confidence=0.0, probabilities={"billing": 0.5, "tech": 0.5}), 0.0
        )
        is False
    )
    assert needs_escalation(noul_q, NoulAnswer(noul=0.5), 0.0) is False

    # Choice gating (strict < threshold).
    assert needs_escalation(choice_q, high_choice, 0.6) is False
    assert needs_escalation(choice_q, boundary_choice, 0.6) is False
    assert needs_escalation(choice_q, low_choice, 0.6) is True
    assert (
        needs_escalation(single_choice_q, ChoiceAnswer(choice="only", confidence=1.0, probabilities={"only": 1.0}), 1.0)
        is False
    )

    # Score gating.
    high_score = ScoreAnswer(
        score=1.9, confidence=0.8, legend=score_q.legend(), probabilities={"0": 0.05, "1": 0.1, "2": 0.85}
    )
    low_score = ScoreAnswer(
        score=1.0, confidence=0.2, legend=score_q.legend(), probabilities={"0": 0.3, "1": 0.45, "2": 0.25}
    )
    assert needs_escalation(score_q, high_score, 0.5) is False
    assert needs_escalation(score_q, low_score, 0.5) is True
    assert (
        needs_escalation(
            single_score_q,
            ScoreAnswer(score=0.0, confidence=1.0, legend=single_score_q.legend(), probabilities={"0": 1.0}),
            1.0,
        )
        is False
    )

    # Noul margin gating: |2 * noul - 1| < threshold.
    assert answer_confidence(noul_q, NoulAnswer(noul=0.9)) == 0.8
    assert answer_confidence(noul_q, NoulAnswer(noul=0.1)) == 0.8
    assert answer_confidence(noul_q, NoulAnswer(noul=0.5)) == 0.0
    assert needs_escalation(noul_q, NoulAnswer(noul=0.9), 0.6) is False
    assert needs_escalation(noul_q, NoulAnswer(noul=0.1), 0.6) is False
    assert needs_escalation(noul_q, NoulAnswer(noul=0.5), 0.6) is True
    assert needs_escalation(noul_q, NoulAnswer(noul=0.7), 0.6) is True

    # Dict-form inputs work as well.
    assert needs_escalation({"type": "noul"}, {"type": "noul", "noul": 0.55}, 0.5) is True
    assert needs_escalation({"type": "choice", "criteria": {"a": None, "b": None}}, {"confidence": 0.9}, 0.5) is False


def test_payload_and_response_parsing_all_question_types():
    choice_q = ChoiceQuestion(
        type="choice",
        instructions="Which team?",
        criteria={"billing": "Payment", "technical": "Bugs", "sales": "Pricing"},
    )
    score_q = ScoreQuestion(
        type="score",
        instructions="Severity?",
        criteria=[{"what": "cosmetic", "examples": ["typo"]}, "degraded", "blocking"],
    )
    noul_q = NoulQuestion(type="noul", instructions="Refund?", criteria={"true": "asks money back", "false": "no"})

    choice_payload = build_escalation_payload("team", choice_q, "Charged twice", "qwen2.5-7b-instruct")
    assert choice_payload["model"] == "qwen2.5-7b-instruct"
    assert choice_payload["temperature"] == 0.0
    assert choice_payload["response_format"]["type"] == "json_schema"
    assert choice_payload["response_format"]["json_schema"]["strict"] is True
    assert choice_payload["response_format"]["json_schema"]["schema"]["properties"]["choice"]["enum"] == [
        "billing",
        "technical",
        "sales",
    ]

    parsed_choice = parse_escalation_response(
        choice_q,
        _chat_completion('{"choice": "billing", "confidence": 0.85}'),
    )
    assert isinstance(parsed_choice, ChoiceAnswer)
    assert parsed_choice.choice == "billing"
    assert parsed_choice.confidence == 0.85
    assert set(parsed_choice.probabilities) == {"billing", "technical", "sales"}
    assert abs(sum(parsed_choice.probabilities.values()) - 1.0) < 1e-3
    assert parsed_choice.probabilities["billing"] == max(parsed_choice.probabilities.values())

    # 255-option choice at confidence=0.0 stays non-negative and sums to 1.0.
    many_q = ChoiceQuestion(type="choice", criteria={str(i): None for i in range(255)})
    many_ans = parse_escalation_response(many_q, _chat_completion('{"choice": "42", "confidence": 0.0}'))
    assert isinstance(many_ans, ChoiceAnswer)
    assert min(many_ans.probabilities.values()) >= 0.0
    assert abs(sum(many_ans.probabilities.values()) - 1.0) < 1e-3

    # Score parsing (integer and fractional, plus markdown-fenced and <think>-prefixed output).
    score_payload = build_escalation_payload("sev", score_q, "Crashes Safari", "qwen2.5-7b-instruct")
    assert score_payload["response_format"]["json_schema"]["schema"]["properties"]["score"]["maximum"] == 2
    parsed_score = parse_escalation_response(
        score_q,
        _chat_completion(
            '<think>Safari crash without workaround is blocking.</think>\n```json\n{"score": 2, "confidence": 0.9}\n```'
        ),
    )
    assert isinstance(parsed_score, ScoreAnswer)
    assert parsed_score.score == 2.0
    assert parsed_score.confidence == 0.9
    assert parsed_score.legend == score_q.legend()
    assert set(parsed_score.probabilities) == {"0", "1", "2"}
    assert abs(sum(parsed_score.probabilities.values()) - 1.0) < 1e-3
    assert parsed_score.probabilities["2"] > parsed_score.probabilities["0"]

    parsed_frac_score = parse_escalation_response(
        score_q,
        _chat_completion('{"score": 1.4, "confidence": 0.7}'),
    )
    assert isinstance(parsed_frac_score, ScoreAnswer)
    assert parsed_frac_score.score == 1.4
    assert parsed_frac_score.probabilities == {"0": 0.0, "1": 0.6, "2": 0.4}

    # Noul parsing.
    noul_payload = build_escalation_payload("refund", noul_q, "Please refund me", "qwen2.5-7b-instruct")
    assert "Yes/True definition: asks money back" in noul_payload["messages"][1]["content"]
    parsed_noul = parse_escalation_response(noul_q, _chat_completion('{"noul": 0.94}'))
    assert parsed_noul == NoulAnswer(noul=0.94)


def test_server_disabled_escalation_makes_no_http_calls():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_chat_completion('{"score": 0, "confidence": 1.0}'))

    backend = StaticScoreBackend({"bug_severity": [0.33, 0.34, 0.33]})
    # Even if URL is given, threshold=0.0 keeps escalation off.
    settings = Settings(escalation_url="http://127.0.0.1:1234", escalation_threshold=0.0)
    app = create_app(
        settings,
        Engine(backend, settings.model_name, temperature=1.0),
        escalation_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        r = client.post("/v1/systemone", json=SCORE_REQ)
        assert r.status_code == 200
        assert calls == 0
        assert client.get("/stats").json()["escalation"] == {"enabled": False}


def test_server_selective_escalation_with_mock_transport():
    seen_requests: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body))
        user_msg = body["messages"][1]["content"]
        if "Question (refund)" in user_msg:
            return httpx.Response(200, json=_chat_completion('{"noul": 0.96}'))
        if "Question (urgency)" in user_msg:
            return httpx.Response(200, json=_chat_completion('{"noul": 0.88}'))
        return httpx.Response(200, json=_chat_completion('{"choice": "sales", "confidence": 0.99}'))

    # team is high confidence (0.95 vs 0.025/0.025 -> conf 0.925), refund & urgency are ambiguous (~0.5).
    backend = StaticScoreBackend(
        {
            "team": [0.95, 0.025, 0.025],
            "refund": [0.5, 0.5],
            "urgency": [0.52, 0.48],
        }
    )
    settings = Settings(
        escalation_url="http://127.0.0.1:1234",
        escalation_model="qwen2.5-7b-instruct",
        escalation_threshold=0.6,
    )
    app = create_app(
        settings,
        Engine(backend, settings.model_name, temperature=1.0),
        escalation_transport=httpx.MockTransport(handler),
    )
    with TestClient(app) as client:
        r = client.post("/v1/systemone", json=CHOICE_REQ)
        assert r.status_code == 200, r.text
        answers = r.json()["answers"]
        # High-confidence GLiFormer choice is preserved (was NOT escalated).
        assert answers["team"]["choice"] == "billing"
        # Low-confidence nouls were escalated to Qwen.
        assert answers["refund"]["noul"] == 0.96
        assert answers["urgency"]["noul"] == 0.88
        assert len(seen_requests) == 2
        assert all(url == "http://127.0.0.1:1234/v1/chat/completions" for url, _ in seen_requests)
        assert all(req["model"] == "qwen2.5-7b-instruct" for _, req in seen_requests)

        stats = client.get("/stats").json()["escalation"]
        assert stats == {
            "enabled": True,
            "model": "qwen2.5-7b-instruct",
            "threshold": 0.6,
            "timeout_ms": 2500,
            "triggered": 2,
            "succeeded": 2,
            "fallbacks": 0,
        }


def test_local_http_server_and_error_fallbacks():
    mode = {"kind": "ok"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            schema_name = payload["response_format"]["json_schema"]["name"]

            if mode["kind"] == "timeout":
                time.sleep(0.25)
            elif mode["kind"] == "http_500":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"internal error")
                return
            elif mode["kind"] == "bad_json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{not valid json")
                return
            elif mode["kind"] == "bad_content":
                body = json.dumps(_chat_completion("Sorry, I cannot help.")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            elif mode["kind"] == "bad_schema":
                if schema_name == "jeff_choice_answer":
                    content = '{"choice": "nonexistent_option", "confidence": 0.9}'
                elif schema_name == "jeff_score_answer":
                    content = '{"score": 99, "confidence": 0.9}'
                else:
                    content = '{"noul": 1.5}'
                body = json.dumps(_chat_completion(content)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return

            if schema_name == "jeff_score_answer":
                content = '{"score": 2, "confidence": 0.95}'
            elif schema_name == "jeff_choice_answer":
                content = '{"choice": "technical", "confidence": 0.91}'
            else:
                content = '{"noul": 0.87}'
            body = json.dumps(_chat_completion(content)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        backend = StaticScoreBackend(
            {
                "bug_severity": [0.4, 0.4, 0.2],  # GLiFormer score = 0*0.4 + 1*0.4 + 2*0.2 = 0.8, low conf = 0.1
                "team": [0.4, 0.3, 0.3],  # GLiFormer choice = "billing", low conf = 0.1
                "refund": [0.5, 0.5],  # GLiFormer noul = 0.5
                "urgency": [0.5, 0.5],  # GLiFormer noul = 0.5
            }
        )
        settings = Settings(
            escalation_url=f"http://127.0.0.1:{port}",
            escalation_threshold=0.5,
            escalation_timeout_ms=100,
        )
        app = create_app(settings, Engine(backend, settings.model_name, temperature=1.0))

        with TestClient(app) as client:
            # 1) Happy path over real local HTTP server for score + choice + noul.
            r_score = client.post("/v1/systemone", json=SCORE_REQ)
            assert r_score.status_code == 200
            assert r_score.json()["answers"]["bug_severity"]["score"] == 2.0

            r_choice = client.post("/v1/systemone", json=CHOICE_REQ)
            assert r_choice.status_code == 200
            a = r_choice.json()["answers"]
            assert a["team"]["choice"] == "technical"
            assert a["refund"]["noul"] == 0.87
            assert a["urgency"]["noul"] == 0.87

            # 2) Timeout, HTTP 500, malformed JSON, non-JSON content, and schema-violating responses
            # all gracefully fall back to GLiFormer's original answers.
            for kind in ("timeout", "http_500", "bad_json", "bad_content", "bad_schema"):
                mode["kind"] = kind
                fb_score = client.post("/v1/systemone", json=SCORE_REQ)
                assert fb_score.status_code == 200, kind
                assert fb_score.json()["answers"]["bug_severity"]["score"] == 0.8, kind

                fb_choice = client.post("/v1/systemone", json=CHOICE_REQ)
                assert fb_choice.status_code == 200, kind
                fb_answers = fb_choice.json()["answers"]
                assert fb_answers["team"]["choice"] == "billing", kind
                assert fb_answers["refund"]["noul"] == 0.5, kind

            stats = client.get("/stats").json()["escalation"]
            assert stats["succeeded"] == 4
            assert stats["fallbacks"] == 20
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


async def test_escalation_client_unreachable_port_fallback():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    req = SystemOneRequest.model_validate(SCORE_REQ)
    q = req.questions["bug_severity"]
    assert isinstance(q, ScoreQuestion)
    gliformer_ans = ScoreAnswer(
        score=0.8,
        confidence=0.1,
        legend=q.legend(),
        probabilities={"0": 0.4, "1": 0.4, "2": 0.2},
    )
    async with EscalationClient(
        base_url=f"http://127.0.0.1:{unused_port}",
        threshold=0.5,
        timeout_ms=200,
    ) as client:
        out = await client.escalate_question("bug_severity", q, "Safari crash", gliformer_ans)
        assert out == gliformer_ans
        assert client.stats.triggered == 1
        assert client.stats.fallbacks == 1
        assert client.stats.succeeded == 0


async def test_escalation_client_rejects_non_numeric_and_bool_values():
    req = SystemOneRequest.model_validate(
        {
            "state": "Please refund",
            "model": "jev-latest",
            "questions": {"refund": {"type": "noul", "instructions": "Refund?"}},
        }
    )
    q = req.questions["refund"]
    fallback = NoulAnswer(noul=0.5)

    for bad_payload in (
        _chat_completion('{"noul": true}'),
        _chat_completion('{"noul": "yes"}'),
        _chat_completion('{"noul": -0.2}'),
        _chat_completion('{"wrong": 0.9}'),
        {"choices": []},
    ):
        transport = httpx.MockTransport(lambda _req, p=bad_payload: httpx.Response(200, json=p))
        async with EscalationClient(
            base_url="http://127.0.0.1:1234",
            threshold=0.5,
            transport=transport,
        ) as client:
            ans = await client.escalate_question("refund", q, "Please refund", fallback)
            assert ans == fallback
            assert client.stats.fallbacks == 1
