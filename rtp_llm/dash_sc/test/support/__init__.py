"""Shared test helpers for ``rtp_llm.dash_sc`` test suites.

Re-exports the fakes / proto builders / dsv4 tokenizer fixtures / assertion
helpers that used to be duplicated across ``inference/servicer_test.py``,
``proxy/servicer_test.py``, ``codec_test.py``, ``inference/request_smoke_test.py``,
``inference/grpc_inproc_smoke_test.py`` and ``proxy/inference_e2e_smoke_test.py``.

Underscore-prefixed names are preserved so existing call sites can switch to
``from rtp_llm.dash_sc.test.support.fakes import _FakeAsyncStream`` with zero
behavioral change. Tests should NOT monkeypatch attributes on this module —
monkeypatch the caller's local binding instead.
"""

from rtp_llm.dash_sc.test.support.asserts import (
    _assert_parameter_error_response,
    _finish_reason,
)
from rtp_llm.dash_sc.test.support.dsv4 import (
    _GenerateEnvCfg,
    _dsv4_tokenizer,
    _gen_ids,
)
from rtp_llm.dash_sc.test.support.fakes import (
    _drain,
    _FakeAsyncStream,
    _FakeVisitor,
    _MultiStreamVisitor,
)
from rtp_llm.dash_sc.test.support.proto import (
    _add_tensor,
    _make_request,
    _make_response,
    _unpack_int32_le,
)

__all__ = [
    "_FakeAsyncStream",
    "_FakeVisitor",
    "_MultiStreamVisitor",
    "_drain",
    "_add_tensor",
    "_make_request",
    "_make_response",
    "_unpack_int32_le",
    "_dsv4_tokenizer",
    "_GenerateEnvCfg",
    "_gen_ids",
    "_finish_reason",
    "_assert_parameter_error_response",
]
