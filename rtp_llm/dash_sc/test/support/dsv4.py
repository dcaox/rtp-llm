"""DSV4 fake-tokenizer + generate-env fixture shared across dash_sc tests.

The fake tokenizer ships two flavors:

* The strict mapping from ``inference/servicer_test.py`` — raises ``KeyError``
  on unknown text. Returned by :func:`_dsv4_tokenizer` for unit-test paths
  that want to assert every encoded string is one of the known think tags.

* A ``fallback=True`` form (``request_smoke_test``-style) that returns
  ``[ord(c) % 65535 for c in text]`` for unknown text. Used by the
  fixture-driven smokes that feed arbitrary prompts.

``_gen_ids`` decodes the ``generated_ids`` output tensor off a streaming
response chunk.
"""

from __future__ import annotations

from rtp_llm.dash_sc.test.support.proto import _unpack_int32_le

# Identical mapping shared by servicer_test._dsv4_tokenizer and
# request_smoke_test._DSV4Tokenizer — single source of truth here.
_DSV4_TOKEN_MAPPING: dict[str, list[int]] = {
    "<think>\n": [128821, 198],
    "</think>\n\n": [128822, 271],
    "<think>\n\n</think>\n\n": [128821, 271, 128822, 271],
    "</think>": [128822],
}


class _FakeTokenizer:
    """Minimal tokenizer stub with optional fallback encoding."""

    eos_token_id = 2
    vocab_size = 200000

    def __init__(self, mapping: dict[str, list[int]], fallback: bool = False):
        self._mapping = mapping
        self._fallback = fallback
        self.encode_calls: list[tuple[str, bool]] = []

    def encode(self, text, add_special_tokens=True):
        self.encode_calls.append((text, add_special_tokens))
        if text in self._mapping:
            return list(self._mapping[text])
        if self._fallback:
            return [ord(c) % 65535 for c in text]
        # Match servicer_test behavior: KeyError on unknown text.
        return list(self._mapping[text])


def _dsv4_tokenizer(fallback: bool = False) -> _FakeTokenizer:
    """Return a fresh DSV4-shape fake tokenizer.

    ``fallback=False`` (default) matches the servicer_test contract — unknown
    text raises ``KeyError``. ``fallback=True`` matches the request_smoke_test
    contract — unknown text is encoded char-by-char.
    """
    return _FakeTokenizer(_DSV4_TOKEN_MAPPING, fallback=fallback)


class _GenerateEnvCfg:
    think_mode = 1
    think_end_token_id = -1
    think_start_tag = "<think>\n"
    think_end_tag = "</think>\n\n"


def _gen_ids(chunk) -> list[int]:
    infer = chunk.infer_response
    for i, out in enumerate(infer.outputs):
        if out.name == "generated_ids":
            shape = list(out.shape)
            declared_len = shape[-1] if shape else 0
            if declared_len <= 0:
                return []
            return _unpack_int32_le(infer.raw_output_contents[i])
    return []
