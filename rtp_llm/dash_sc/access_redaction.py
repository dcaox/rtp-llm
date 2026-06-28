"""Access-log control-plane redaction primitives.

``GrpcAccessRecord`` captures request metadata + parameters into the access
log. Some keys (api keys, tokens, signatures) MUST be redacted before reaching
disk; others (``eos_token_id`` / ``token_id``) are legitimately part of the
generation control plane and stay visible. Token-id-shaped fields can also
include access tokens, so the classifier keeps a small allowlist of
``*_token_id``/``*_token_ids`` suffixes and treats everything else with a
``token`` part as sensitive.

This module is purely classification + payload sanitization. It does not log,
flush, or interact with kmonitor.
"""

from __future__ import annotations

import json
import re
from typing import Any

_MAX_CONTROL_STRING_LEN = 4096
_MAX_CONTROL_DEPTH = 8
_REDACTED_CONTROL_VALUE = "<redacted>"
_SENSITIVE_KEY_PARTS = {
    "auth",
    "authentication",
    "authorization",
    "bearer",
    "cookie",
    "credential",
    "credentials",
    "jwt",
    "password",
    "passwd",
    "private",
    "session",
    "sig",
    "secret",
    "signature",
    "sts",
}
_SENSITIVE_TOKEN_CONTEXT_PARTS = {
    "access",
    "auth",
    "authentication",
    "authorization",
    "bearer",
    "credential",
    "credentials",
    "jwt",
    "refresh",
    "security",
    "session",
    "sts",
}
_SENSITIVE_TOKEN_EXACT_KEYS = {
    "access_token",
    "api_key",
    "apikey",
    "authorization_token",
    "id_token",
    "refresh_token",
    "session_token",
    "token",
}
_TOKEN_ID_EXACT_KEYS = {"eos_token_id", "token_id"}


def _normalized_control_key(key: Any) -> str:
    key_str = str(key)
    key_str = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key_str)
    key_str = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", key_str)
    return re.sub(r"[^a-z0-9]+", "_", key_str.lower()).strip("_")


def _is_sensitive_control_key(key: Any) -> bool:
    normalized = _normalized_control_key(key)
    if not normalized or normalized in _TOKEN_ID_EXACT_KEYS:
        return False
    if normalized in _SENSITIVE_TOKEN_EXACT_KEYS:
        return True
    if "api_key" in normalized or "apikey" in normalized:
        return True
    if "access_key" in normalized or "accesskey" in normalized:
        return True
    parts = set(normalized.split("_"))
    if parts & _SENSITIVE_KEY_PARTS:
        return True
    if "token" in parts:
        if parts & _SENSITIVE_TOKEN_CONTEXT_PARTS:
            return True
        return not (
            normalized.endswith("_token_id") or normalized.endswith("_token_ids")
        )
    return False


def _control_value(value: Any, *, key: Any = None, depth: int = 0) -> Any:
    """Return a JSON-safe control-plane value without large binary payloads."""
    if key is not None and _is_sensitive_control_key(key):
        return _REDACTED_CONTROL_VALUE
    if depth >= _MAX_CONTROL_DEPTH:
        return "<max_depth>"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, bytes):
        return {"byte_len": len(value), "omitted": "bytes"}
    if isinstance(value, str):
        if len(value) > _MAX_CONTROL_STRING_LEN:
            return {
                "value": value[:_MAX_CONTROL_STRING_LEN],
                "truncated": True,
                "original_len": len(value),
            }
        return value
    if isinstance(value, dict):
        return {
            str(k): _control_value(v, key=k, depth=depth + 1) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_control_value(v, depth=depth + 1) for v in value]
    return str(value)


def _proto_parameter_value(key: Any, param) -> Any:
    try:
        if param.HasField("string_param"):
            value = param.string_param
            if _is_sensitive_control_key(key):
                return _REDACTED_CONTROL_VALUE
            try:
                return _control_value(json.loads(value), key=key)
            except Exception:
                return _control_value(value, key=key)
        if param.HasField("int64_param"):
            return _control_value(int(param.int64_param), key=key)
        if param.HasField("bool_param"):
            return _control_value(bool(param.bool_param), key=key)
        if param.HasField("double_param"):
            return _control_value(float(param.double_param), key=key)
    except Exception:
        return _control_value(str(param), key=key)
    return _control_value(str(param), key=key)


def _redact_metadata_entry(key: str, value: Any) -> Any:
    """Build the access-log value for one gRPC metadata header.

    ``-bin`` keys never embed their raw bytes; sensitive bin headers collapse
    to the redaction sentinel while non-sensitive ones report a ``byte_len``
    summary.
    """
    if key.endswith("-bin"):
        if _is_sensitive_control_key(key):
            return _REDACTED_CONTROL_VALUE
        out = {"omitted": "binary_metadata"}
        try:
            out["byte_len"] = len(value)
        except Exception:
            pass
        return out
    return _control_value(value, key=key)
