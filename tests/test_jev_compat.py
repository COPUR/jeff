"""Contracts a jev browser agent relies on (jev-ultrafast's validate_choice)."""

from jeff.server.config import Settings
from tests.test_server import make_client

# Shape jev-ultrafast sends: nested state, dict instructions, dict option descriptions.
AGENT_REQ = {
    "model": "jev-latest",
    "state": {
        "page": {"url": "https://example.test/", "title": "Flights", "text": "Where to?"},
        "elements": [{"index": "1", "label": "Where to?", "operations": ["TYPE_TEXT"]}],
        "recent_actions": [],
    },
    "questions": {
        "operation": {
            "type": "choice",
            "criteria": {"CLICK": "Click an element.", "TYPE_TEXT": "Enter text.", "DONE": "Finished."},
            "instructions": {"goal": "Fly to London", "rules": "Advance the goal."},
        },
        "type_text_target": {
            "type": "choice",
            "criteria": {"1": {"element": "[1] Where to?", "current_value": "", "role": "combobox"}},
            "instructions": {"goal": "Fly to London", "operation": "TYPE_TEXT", "rules": ["Advance.", "Pick one."]},
        },
    },
}


def choice_request(n):
    return {
        "model": "jev-latest",
        "state": "page",
        "questions": {"target": {"type": "choice", "criteria": {str(i): f"element {i}" for i in range(1, n + 1)}}},
    }


def test_default_label_limit_matches_jev_cardinality():
    # Settings reads the environment at import time, like the server does.
    assert Settings().max_labels_per_question == 255


def test_255_options_accepted_256_rejected():
    with make_client(max_labels_per_question=255)[0] as c:
        assert c.post("/v1/systemone", json=choice_request(255)).status_code == 200
        r = c.post("/v1/systemone", json=choice_request(256))
        assert r.status_code == 422 and r.json()["detail"][0]["loc"][-1] == "criteria"


def test_agent_request_answers_satisfy_jev_ultrafast_validation():
    with make_client()[0] as c:
        r = c.post("/v1/systemone", json=AGENT_REQ)
        assert r.status_code == 200, r.text
        for name, question in AGENT_REQ["questions"].items():
            a = r.json()["answers"][name]
            probabilities = a["probabilities"]
            assert set(probabilities) == set(question["criteria"])
            assert a["choice"] in question["criteria"]
            assert abs(sum(probabilities.values()) - 1) < 0.02
            assert probabilities[a["choice"]] >= max(probabilities.values()) - 1e-6
            assert 0 <= a["confidence"] <= 1
