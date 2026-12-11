"""The decisions backend, fed canned replies in the documented shape. No request leaves."""

import io
import json
import urllib.error

import pytest

from dskit import decisions

OPTIONS = {"bug": "Something is broken.", "idea": "A request for something new."}
SETTINGS = {"base_url": "https://example.test/api/alpha", "model": "m", "api_key": "k"}


def reply(answer, cost=0.00002):
    """Return a canned 200 reply that holds one answer, as ``urlopen`` would."""
    body = {"answers": {"answer": answer}, "model": "m-1", "usage": {"cost": cost,
            "input_tokens": 476, "output_tokens": 70}}  # fmt: skip
    return io.BytesIO(json.dumps(body).encode("utf-8"))


def http_error(code, body=None, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    text = json.dumps(body or {"error": {"code": code, "message": "nope"}}).encode("utf-8")
    return urllib.error.HTTPError("https://example.test", code, "error", headers, io.BytesIO(text))


class FakeService:
    """Stands in for ``urlopen``: returns or raises the next canned reply, and keeps requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        next_reply = self.replies.pop(0)
        if isinstance(next_reply, Exception):
            raise next_reply
        return next_reply


def run(service, **options):
    waits = []
    result = decisions.decide(
        "The editor crashes on save.", "What is it?", OPTIONS, **SETTINGS,
        urlopen=service, sleep=waits.append, **options,
    )  # fmt: skip
    return result, waits


def test_a_choice_returns_the_option_probabilities_and_cost():
    answer = {"type": "choice", "choice": "bug", "confidence": 0.75,
              "probabilities": {"bug": 0.84, "idea": 0.16}}  # fmt: skip
    service = FakeService(reply(answer))
    result, _ = run(service)
    assert result == {"choice": "bug", "probabilities": {"bug": 0.84, "idea": 0.16},
                      "cost": 0.00002, "input_tokens": 476, "failure": None}  # fmt: skip
    request = service.requests[0]
    assert request.full_url == "https://example.test/api/alpha/decisions"
    assert request.get_header("Authorization") == "Bearer k"
    sent = json.loads(request.data)
    assert sent["model"] == "m"
    assert sent["state"] == {"text": "The editor crashes on save."}
    assert sent["questions"]["answer"] == {"type": "choice", "instructions": "What is it?",
                                           "criteria": OPTIONS}  # fmt: skip


def test_a_refusal_is_a_format_failure():
    result, _ = run(FakeService(reply({"type": "refusal"})))
    assert result["choice"] is None
    assert result["failure"] == "refusal"
    assert result["cost"] == 0.00002


def test_an_option_not_offered_is_a_format_failure():
    answer = {"type": "choice", "choice": "praise", "probabilities": {"praise": 1.0}}
    result, _ = run(FakeService(reply(answer)))
    assert result["choice"] is None
    assert result["failure"] == "unknown option"


def test_a_reply_in_another_shape_stops_instead_of_being_saved():
    service = FakeService(io.BytesIO(json.dumps({"answers": {}, "usage": {}}).encode()))
    with pytest.raises(RuntimeError, match="shape"):
        run(service)
    odd = FakeService(reply({"type": "score", "score": 1.0}))
    with pytest.raises(RuntimeError, match="shape"):
        run(odd)


@pytest.mark.parametrize("body", ['["a", "list"]', "<html>Bad gateway</html>", '"text"', ""])
def test_a_reply_that_is_not_a_json_object_stops_and_is_quoted(body):
    with pytest.raises(RuntimeError, match="shape") as stopped:
        run(FakeService(io.BytesIO(body.encode())))
    assert body[:20] in str(stopped.value)


@pytest.mark.parametrize(
    ("probabilities", "cost"),
    [
        ({"bug": 1.7, "idea": 0.1}, 0.00002),
        ({"bug": "x", "idea": 0.1}, 0.00002),
        ({"bug": True, "idea": 0.1}, 0.00002),
        ({"bug": 0.9, "idea": 0.1}, "free"),
        ({"bug": 0.9, "idea": 0.1}, -1),
    ],
)
def test_a_probability_or_a_cost_that_is_not_a_sound_number_stops(probabilities, cost):
    answer = {"type": "choice", "choice": "bug", "probabilities": probabilities}
    with pytest.raises(RuntimeError, match="shape"):
        run(FakeService(reply(answer, cost=cost)))


def test_a_reply_with_no_cost_and_no_probabilities_is_still_an_answer():
    result, _ = run(FakeService(reply({"type": "choice", "choice": "bug"}, cost=None)))
    assert result["choice"] == "bug"
    assert result["probabilities"] is None and result["cost"] is None


def test_a_dropped_connection_is_tried_again():
    answer = {"type": "choice", "choice": "bug"}
    service = FakeService(urllib.error.URLError("reset"), TimeoutError(), reply(answer))
    result, waits = run(service, wait=1.0)
    assert result["choice"] == "bug"
    assert waits == [1.0, 2.0]
    with pytest.raises(TimeoutError):
        run(FakeService(TimeoutError(), TimeoutError()), retries=1)


def test_a_bad_retry_after_falls_back_to_the_wait():
    answer = {"type": "choice", "choice": "bug"}
    service = FakeService(http_error(429, retry_after="-1"), http_error(429, retry_after="nan"),
                          reply(answer))  # fmt: skip
    assert run(service, wait=1.0)[1] == [1.0, 2.0]


def test_a_429_is_tried_again_then_succeeds():
    answer = {"type": "choice", "choice": "idea"}
    service = FakeService(http_error(429), http_error(503, retry_after="7"), reply(answer))
    result, waits = run(service, wait=1.5)
    assert result["choice"] == "idea"
    assert result["probabilities"] is None
    assert waits == [1.5, 7.0]
    assert len(service.requests) == 3


def test_a_429_that_never_ends_stops_with_the_status():
    service = FakeService(*[http_error(429) for _ in range(3)])
    with pytest.raises(RuntimeError, match="429"):
        run(service, retries=2)


def test_other_errors_stop_at_once_with_the_message():
    service = FakeService(http_error(401, {"error": {"message": "Missing Authentication"}}))
    with pytest.raises(RuntimeError, match="401.*Missing Authentication"):
        run(service)
    assert len(service.requests) == 1
    no_credit = FakeService(http_error(402))
    with pytest.raises(RuntimeError, match="402"):
        run(no_credit)
    cap = {"error": {"metadata": {"limit_source": "openrouter_in_flight_budget"}}}
    busy = FakeService(http_error(402, cap), reply({"type": "choice", "choice": "bug"}))
    assert run(busy)[0]["choice"] == "bug"


def test_a_missing_key_stops_before_any_request(monkeypatch):
    service = FakeService()
    with pytest.raises(ValueError, match="DSKIT_DECISIONS_API_KEY"):
        decisions.decide("text", "What?", OPTIONS, base_url="https://example.test",
                         model="m", api_key="", urlopen=service)  # fmt: skip
    assert service.requests == []
    for name in ("DSKIT_DECISIONS_API_KEY", "DSKIT_DECISIONS_BASE_URL", "DSKIT_DECISIONS_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert decisions.endpoint() is None
    assert decisions.describe() == "model: typesafe/jev-1.13 (decisions endpoint)"


def test_endpoint_reads_the_settings_with_defaults(monkeypatch):
    monkeypatch.setenv("DSKIT_DECISIONS_API_KEY", " k ")
    monkeypatch.delenv("DSKIT_DECISIONS_BASE_URL", raising=False)
    monkeypatch.delenv("DSKIT_DECISIONS_MODEL", raising=False)
    assert decisions.endpoint() == {"base_url": decisions.DEFAULT_BASE_URL,
                                    "model": decisions.DEFAULT_MODEL, "api_key": "k"}  # fmt: skip
    monkeypatch.setenv("DSKIT_DECISIONS_BASE_URL", "http://localhost:9000/v1/")
    monkeypatch.setenv("DSKIT_DECISIONS_MODEL", "other/model")
    assert decisions.endpoint()["base_url"] == "http://localhost:9000/v1"
    assert decisions.describe() == "model: other/model (decisions endpoint)"
