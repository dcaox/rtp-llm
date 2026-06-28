"""Async-stream / visitor fakes shared across dash_sc tests.

Authoritative versions:

- ``_FakeAsyncStream`` comes from ``inference/servicer_test.py`` — the most
  complete implementation, with optional ``raise_after`` error injection and
  ``aclose_called`` introspection. Strictly a superset of the slimmer copies
  in ``request_smoke_test.py`` / ``proxy/inference_e2e_smoke_test.py``.

- ``_FakeVisitor`` is the ``servicer_test.py`` variant (single prebuilt
  stream) extended to also accept a raw chunk list (the
  ``inference_e2e_smoke_test.py`` shape) — in that case it builds a fresh
  ``_FakeAsyncStream`` on each ``enqueue`` call. ``captured`` is exposed as an
  alias of ``generate_inputs`` so the e2e smoke can read it under the old
  attribute name.

- ``_MultiStreamVisitor`` is unchanged from ``servicer_test.py``.

- ``_drain`` is the trivial async-iter collector used by both ``servicer_test``
  and ``proxy/servicer_test``.
"""

from __future__ import annotations

from typing import Iterable


class _FakeAsyncStream:
    """Simple async iterator over a fixed chunk list, with optional error injection."""

    def __init__(self, chunks: Iterable, raise_after: int | None = None):
        self._chunks = list(chunks)
        self._raise_after = raise_after
        self._emitted = 0
        self.aclose_called = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._raise_after is not None and self._emitted >= self._raise_after:
            raise RuntimeError("backend down")
        if self._emitted >= len(self._chunks):
            raise StopAsyncIteration
        item = self._chunks[self._emitted]
        self._emitted += 1
        return item

    async def aclose(self):
        self.aclose_called = True


class _FakeVisitor:
    """Async ``enqueue`` that returns a prebuilt stream.

    Two accepted call shapes:

    * ``_FakeVisitor(stream)`` — return the same prebuilt ``_FakeAsyncStream``
      on every ``enqueue`` call (servicer_test / request_smoke_test).
    * ``_FakeVisitor(chunks=[...])`` or any non-``_FakeAsyncStream`` iterable —
      build a fresh ``_FakeAsyncStream`` from the chunks per ``enqueue`` call
      (inference_e2e_smoke_test).
    """

    def __init__(self, stream_or_chunks):
        if isinstance(stream_or_chunks, _FakeAsyncStream):
            self._stream = stream_or_chunks
            self._chunks = None
        else:
            self._stream = None
            self._chunks = list(stream_or_chunks)
        self.enqueue_called = 0
        self.last_generate_input = None
        self.generate_inputs: list = []

    @property
    def captured(self) -> list:
        """Back-compat alias used by ``proxy/inference_e2e_smoke_test``."""
        return self.generate_inputs

    async def enqueue(self, generate_input):
        self.enqueue_called += 1
        self.last_generate_input = generate_input
        self.generate_inputs.append(generate_input)
        if self._stream is not None:
            return self._stream
        return _FakeAsyncStream(self._chunks)


class _MultiStreamVisitor:
    """Async ``enqueue`` that returns one stream per call."""

    def __init__(self, streams: Iterable):
        self._streams = list(streams)
        self.enqueue_called = 0
        self.last_generate_input = None
        self.generate_inputs: list = []

    async def enqueue(self, generate_input):
        self.enqueue_called += 1
        self.last_generate_input = generate_input
        self.generate_inputs.append(generate_input)
        return self._streams[self.enqueue_called - 1]


async def _drain(aiter):
    return [x async for x in aiter]
