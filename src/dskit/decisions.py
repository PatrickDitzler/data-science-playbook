"""Ask a decisions model to choose one option for a text, with a probability for each option.

A decisions model writes no text. It reads a text and a question with fixed options, and
returns the option it chooses and a probability for every option. So there is nothing to
parse, and an answer outside the options cannot happen unless the service sends one.

Three settings, read from the environment like the chat ones in :mod:`dskit.llm`:

* ``DSKIT_DECISIONS_API_KEY``: the key. Nothing is sent without it. Keep it out of files.
* ``DSKIT_DECISIONS_BASE_URL``: the address that ends before ``/decisions``. The default
  is OpenRouter's Decisions API, ``https://openrouter.ai/api/alpha``.
* ``DSKIT_DECISIONS_MODEL``: the model name. The default is ``typesafe/jev-1.13`` (JEV).

The request and the response this module expects, so any service with the same shape
works by changing the settings::

    POST {base_url}/decisions
    Authorization: Bearer {key}
    {"model": "...", "state": {"text": "..."},
     "questions": {"answer": {"type": "choice", "instructions": "...",
                              "criteria": {"option": "what it covers", ...}}}}

    200 {"answers": {"answer": {"type": "choice", "choice": "option", "confidence": 0.9,
                                "probabilities": {"option": 0.9, ...}}},
         "usage": {"cost": 0.00002, "input_tokens": 476}}

An answer of ``{"type": "refusal"}`` means the model declined. A refusal, or an option
that was not offered, counts as a format failure. A reply in any other shape stops with
an error that quotes it, so a change in the service is not saved as answers. That covers
a reply that is not JSON, a probability outside 0 to 1, and a cost that is not a number.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping

#: OpenRouter's Decisions API, checked in December 2026; it is marked alpha there
DEFAULT_BASE_URL = "https://openrouter.ai/api/alpha"
#: JEV, a decisions model from TypeSafe AI, served through OpenRouter
DEFAULT_MODEL = "typesafe/jev-1.13"
_QUESTION = "answer"


def endpoint() -> dict | None:
    """Return the settings from the environment, or None when no key is set."""
    api_key = os.environ.get("DSKIT_DECISIONS_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = os.environ.get("DSKIT_DECISIONS_BASE_URL", "").strip() or DEFAULT_BASE_URL
    model = os.environ.get("DSKIT_DECISIONS_MODEL", "").strip() or DEFAULT_MODEL
    return {"base_url": base_url.rstrip("/"), "model": model, "api_key": api_key}


def describe() -> str:
    """Return one line that says which decisions model answers, without the address or key."""
    found = endpoint()
    model = found["model"] if found else os.environ.get("DSKIT_DECISIONS_MODEL", "").strip()
    return f"model: {model or DEFAULT_MODEL} (decisions endpoint)"


def _retry_wait(error: urllib.error.HTTPError, body: str) -> float | None:
    """Return seconds to wait before trying again, or None when trying again will not help."""
    in_flight = False
    if error.code == 402:  # OpenRouter's short-lived spending cap; other 402s mean no credit
        try:
            limit = json.loads(body)["error"]["metadata"]["limit_source"]
            in_flight = limit == "openrouter_in_flight_budget"
        except (ValueError, KeyError, TypeError):
            pass
    if error.code != 429 and error.code < 500 and not in_flight:
        return None
    try:
        value = float(error.headers.get("Retry-After", ""))
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return min(value, 30.0) if math.isfinite(value) and value > 0 else 0.0


def _unknown_shape(raw: str) -> RuntimeError:
    return RuntimeError(
        f"The decisions endpoint sent a reply in a shape this code does not know: {raw[:300]}"
    )


def _is_number(value, top: float = math.inf) -> bool:
    """Return True for a real number from 0 to ``top``. True and False are not numbers here."""
    is_real = isinstance(value, (int, float)) and not isinstance(value, bool)
    return is_real and 0 <= value <= top


def decide(
    text: str,
    instructions: str,
    options: Mapping[str, str],
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    retries: int = 3,
    wait: float = 2.0,
    timeout: float = 60,
    urlopen: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Return the chosen option and the probabilities for one text and one question.

    The result has ``choice`` (None for a format failure), ``probabilities`` (a dict, or
    None when the service sends none), ``cost``, ``input_tokens``, and ``failure`` (why
    there is no choice, else None). A 429 or 5xx reply, OpenRouter's short-lived
    spending cap (a 402 that names ``openrouter_in_flight_budget``), or a dropped
    connection is tried again up to ``retries`` times, waiting ``wait`` seconds and
    doubling, or as long as the service asks. Any other error stops with the status and
    the service's message.
    """
    if not api_key:
        raise ValueError(
            "No key for the decisions endpoint. Set DSKIT_DECISIONS_API_KEY in the "
            "environment (never in a file), then run again."
        )
    body = {
        "model": model,
        "state": {"text": str(text)},
        "questions": {
            _QUESTION: {"type": "choice", "instructions": instructions, "criteria": dict(options)}
        },
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/decisions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            pause = _retry_wait(error, detail)
            if pause is None or attempt == retries:
                raise RuntimeError(
                    f"The decisions endpoint answered {error.code}: {detail[:300]}"
                ) from None
            sleep(pause or wait * 2**attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if attempt == retries:
                raise
            sleep(wait * 2**attempt)
    try:
        reply = json.loads(raw)
    except ValueError:  # a web page or an empty body, not JSON
        raise _unknown_shape(raw) from None
    usage = (reply.get("usage") if isinstance(reply, dict) else None) or {}
    answers = (reply.get("answers") if isinstance(reply, dict) else None) or {}
    answer = (answers.get(_QUESTION) if isinstance(answers, dict) else None) or {}
    if (
        not isinstance(usage, dict)
        or not isinstance(answer, dict)
        or answer.get("type") not in ("choice", "refusal")
        or (answer.get("type") == "choice" and "choice" not in answer)
    ):
        raise _unknown_shape(json.dumps(reply))
    probabilities = answer.get("probabilities")
    # A bad number would be saved now and mislead later, in the confidence or the cost sum.
    if isinstance(probabilities, dict) and not all(
        _is_number(value, top=1.0) for value in probabilities.values()
    ):
        raise _unknown_shape(json.dumps(reply))
    if usage.get("cost") is not None and not _is_number(usage["cost"]):
        raise _unknown_shape(json.dumps(reply))
    result = {
        "choice": None,
        "probabilities": dict(probabilities) if isinstance(probabilities, dict) else None,
        "cost": usage.get("cost"),
        "input_tokens": usage.get("input_tokens"),
        "failure": None,
    }
    if answer["type"] == "refusal":
        result["failure"] = "refusal"
    elif answer["choice"] not in options:
        result["failure"] = "unknown option"
    else:
        result["choice"] = answer["choice"]
    return result
