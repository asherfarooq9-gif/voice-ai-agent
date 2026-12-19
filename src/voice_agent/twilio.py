"""Twilio webhook request-signature verification (X-Twilio-Signature).

Algorithm, as documented by Twilio: take the full URL Twilio requested, append
each POST parameter as ``name + value`` in alphabetical order of name (values of
a repeated name sorted too), HMAC-SHA1 the result with the account auth token,
base64-encode, and compare with the header. The comparison must be constant
time so the signature cannot be recovered byte-by-byte from response timing.

Only signature verification is implemented here. Streaming the call audio into
the voice pipeline (Twilio Media Streams, mu-law 8 kHz) is NOT implemented, and
the live integration is untested.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from collections.abc import Mapping, Sequence


def compute_signature(auth_token: str, url: str, params: Mapping[str, Sequence[str] | str]) -> str:
    payload = url
    for key in sorted(params):
        values = params[key]
        for value in sorted([values] if isinstance(values, str) else values):
            payload += key + value
    digest = hmac.new(auth_token.encode(), payload.encode(), hashlib.sha1).digest()  # noqa: S324 - mandated by Twilio
    return base64.b64encode(digest).decode()


def verify_signature(
    auth_token: str,
    url: str,
    params: Mapping[str, Sequence[str] | str],
    header: str | None,
) -> bool:
    """Fail closed: no token, no header, or any mismatch -> False."""
    if not auth_token or not header:
        return False
    expected = compute_signature(auth_token, url, params)
    return hmac.compare_digest(expected.encode(), header.encode())
