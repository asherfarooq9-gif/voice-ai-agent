from __future__ import annotations

from collections.abc import Iterator
from urllib.parse import urlencode

import pytest
from starlette.testclient import TestClient

from voice_agent.app import create_app
from voice_agent.config import Settings
from voice_agent.twilio import compute_signature, verify_signature

# Documented Twilio example (https://www.twilio.com/docs/usage/webhooks/webhooks-security)
DOC_URL = "https://mycompany.com/myapp.php?foo=1&bar=2"
DOC_TOKEN = "12345"
DOC_PARAMS = {
    "CallSid": "CA1234567890ABCDE",
    "Caller": "+14158675310",
    "Digits": "1234",
    "From": "+14158675310",
    "To": "+18005551212",
}
DOC_SIGNATURE = "GvWf1cFY/Q7PnoempGyD5oXAezc="
# Second published vector (twilio-python test suite): same URL/token, Caller/From ...309
PARAMS_309 = {**DOC_PARAMS, "Caller": "+14158675309", "From": "+14158675309"}
SIG_309 = "RSOYDt4T1cUTdK1PDd93/VVr8B8="


def test_documented_vectors() -> None:
    assert compute_signature(DOC_TOKEN, DOC_URL, DOC_PARAMS) == DOC_SIGNATURE
    assert compute_signature(DOC_TOKEN, DOC_URL, PARAMS_309) == SIG_309
    assert verify_signature(DOC_TOKEN, DOC_URL, DOC_PARAMS, DOC_SIGNATURE)


def test_param_order_is_irrelevant_but_values_matter() -> None:
    shuffled = dict(reversed(list(DOC_PARAMS.items())))
    assert verify_signature(DOC_TOKEN, DOC_URL, shuffled, DOC_SIGNATURE)
    tampered = {**DOC_PARAMS, "Digits": "9999"}
    assert not verify_signature(DOC_TOKEN, DOC_URL, tampered, DOC_SIGNATURE)
    assert not verify_signature(DOC_TOKEN, DOC_URL + "x", DOC_PARAMS, DOC_SIGNATURE)
    assert not verify_signature("other", DOC_URL, DOC_PARAMS, DOC_SIGNATURE)


@pytest.mark.parametrize("header", [None, "", "short", DOC_SIGNATURE + "x", DOC_SIGNATURE.lower()])
def test_bad_headers_rejected(header: str | None) -> None:
    assert not verify_signature(DOC_TOKEN, DOC_URL, DOC_PARAMS, header)


def test_empty_token_fails_closed() -> None:
    sig = compute_signature("", DOC_URL, DOC_PARAMS)
    assert not verify_signature("", DOC_URL, DOC_PARAMS, sig)


def test_repeated_param_values_are_sorted() -> None:
    a = compute_signature("t", "https://x/y", {"k": ["b", "a"]})
    assert a == compute_signature("t", "https://x/y", {"k": ["a", "b"]})
    assert a == compute_signature(
        "t",
        "https://x/y",
        {
            "k": ["a", "b"],
        },
    )
    assert a != compute_signature("t", "https://x/y", {"k": ["a"]})


@pytest.fixture
def client() -> Iterator[TestClient]:
    cfg = Settings(  # type: ignore[call-arg]
        _env_file=None,
        db_path=":memory:",
        public_base_url="https://voice.example.com",
    )
    object.__setattr__(cfg, "twilio_auth_token", type(cfg.twilio_auth_token)("12345"))
    with TestClient(create_app(cfg)) as c:
        yield c


def post(c: TestClient, params: dict[str, str], sig: str | None, query: str = "") -> int:
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    if sig is not None:
        headers["X-Twilio-Signature"] = sig
    return c.post("/twilio/voice" + query, content=urlencode(params), headers=headers).status_code


def test_webhook_accepts_valid_signature(client: TestClient) -> None:
    url = "https://voice.example.com/twilio/voice"
    sig = compute_signature("12345", url, {"CallSid": "CA1", "From": "+1555"})
    assert post(client, {"CallSid": "CA1", "From": "+1555"}, sig) == 200


def test_webhook_signature_covers_query_string(client: TestClient) -> None:
    sig = compute_signature("12345", "https://voice.example.com/twilio/voice?a=1", {"x": "1"})
    assert post(client, {"x": "1"}, sig, "?a=1") == 200
    assert post(client, {"x": "1"}, sig, "?a=2") == 403


def test_webhook_rejects_bad_missing_and_tampered(client: TestClient) -> None:
    url = "https://voice.example.com/twilio/voice"
    sig = compute_signature("12345", url, {"x": "1"})
    assert post(client, {"x": "1"}, None) == 403
    assert post(client, {"x": "1"}, "AAAA") == 403
    assert post(client, {"x": "2"}, sig) == 403


def test_webhook_body_limit(client: TestClient) -> None:
    assert post(client, {"x": "a" * 40_000}, "sig") == 413


def test_webhook_disabled_without_config() -> None:
    with TestClient(create_app(Settings(_env_file=None, db_path=":memory:"))) as c:  # type: ignore[call-arg]
        assert post(c, {"x": "1"}, "sig") == 503


async def test_non_ascii_content_length_is_rejected_not_a_crash() -> None:
    from types import SimpleNamespace
    from typing import Any, cast

    from voice_agent.app import _read_capped

    fake = cast(Any, SimpleNamespace(headers={"content-length": "\u00b2"}))
    assert await _read_capped(fake, 100) is None
