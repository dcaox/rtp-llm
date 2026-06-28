"""Per-stream response + stats builder for :mod:`servicer`.

The async generator ``iter_real_model_stream_infer`` constructs the same
``(response, stats)`` shape from ~6 different branches (main hot path, empty
chunk, empty outputs_list, three FtRuntimeException flavours, generic
exception). All of them share the same per-stream constants
(``dash_sc_request_id`` / ``model_name`` / ``request_log_tag`` /
``request_input_ids`` / ``return_input_ids`` / ``is_streaming`` /
``generate_config`` / ``eos_token_id`` / ``max_token_id`` /
``request_shape``); only ``go`` and a few overrides change per chunk.

This module gathers those constants into ``EmitContext`` and exposes
``ResponseEmitter`` so the servicer's branches each become a one-line call.
The emitter intentionally does not touch ``access_agg`` (role_addrs accounting
stays in the servicer) or do echo-prefix prepend (that mutates the response
after build and depends on per-stream ``echoed`` state, which lives in the
generator frame).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from rtp_llm.dash_sc.codec import (
    build_finish_reason_done_response,
    build_stream_response_from_generate_outputs,
)
from rtp_llm.dash_sc.proto import predict_v2_pb2

_FINISH_REASON_NOT_FINISHED = 2


@dataclass(frozen=True)
class EmitContext:
    """Per-stream constants threaded into every response builder call."""

    dash_sc_request_id: str
    model_name: str
    request_log_tag: str
    request_input_ids: list[int]
    return_input_ids: bool
    is_streaming: bool
    generate_config: Any
    eos_token_id: Optional[int]
    max_token_id: Optional[int]
    request_shape: Optional[list[int]]


class ResponseEmitter:
    """Build ``(response, stats)`` tuples for one stream.

    ``stats`` shape (consumed by ``DashScInferenceServicer._record_and_report_chunk``):
    ``(delta_len, finished, finish_reason, prompt_token_num, prompt_cached_token_num,
    generated_ids_for_log)``
    """

    __slots__ = ("ctx",)

    def __init__(self, ctx: EmitContext) -> None:
        self.ctx = ctx

    def _build(
        self,
        go: Any,
        *,
        generate_think_token_num: Optional[int] = None,
        finish_reason_override: Optional[int] = None,
    ) -> predict_v2_pb2.ModelStreamInferResponse:
        ctx = self.ctx
        return build_stream_response_from_generate_outputs(
            dash_sc_request_id=ctx.dash_sc_request_id,
            model_name=ctx.model_name,
            go=go,
            request_log_tag=ctx.request_log_tag,
            request_input_ids=ctx.request_input_ids,
            return_input_ids=ctx.return_input_ids,
            is_streaming=ctx.is_streaming,
            generate_config=ctx.generate_config,
            eos_token_id=ctx.eos_token_id,
            max_token_id=ctx.max_token_id,
            generate_think_token_num=generate_think_token_num,
            finish_reason_override=finish_reason_override,
            _request_shape=ctx.request_shape,
        )

    def empty_chunk(
        self,
        go: Any,
        *,
        prompt_token_num: int,
        prompt_cached_token_num: int,
    ) -> tuple[predict_v2_pb2.ModelStreamInferResponse, tuple]:
        """No-content, not-finished chunk (keeps the stream open)."""
        response = self._build(go)
        stats = (
            0,
            False,
            _FINISH_REASON_NOT_FINISHED,
            prompt_token_num,
            prompt_cached_token_num,
            (),
        )
        return response, stats

    def chunk(
        self,
        go: Any,
        *,
        ids_for_accounting,
        response_finished: bool,
        response_finish_reason: int,
        prompt_token_num: int,
        prompt_cached_token_num: int,
        generate_think_token_num: Optional[int] = None,
        finish_reason_override: Optional[int] = None,
    ) -> tuple[predict_v2_pb2.ModelStreamInferResponse, tuple]:
        """Hot-path chunk; caller still owns the echo-prefix prepend mutation."""
        response = self._build(
            go,
            generate_think_token_num=generate_think_token_num,
            finish_reason_override=finish_reason_override,
        )
        stats = (
            len(ids_for_accounting),
            response_finished,
            response_finish_reason,
            prompt_token_num,
            prompt_cached_token_num,
            ids_for_accounting,
        )
        return response, stats

    def finish_reason_done(
        self, finish_reason: int
    ) -> tuple[predict_v2_pb2.ModelStreamInferResponse, tuple]:
        """Terminal frame with empty content and explicit finish_reason."""
        ctx = self.ctx
        response = build_finish_reason_done_response(
            ctx.dash_sc_request_id,
            ctx.model_name,
            finish_reason,
        )
        stats = (0, True, finish_reason, len(ctx.request_input_ids), 0, ())
        return response, stats

    def error(
        self, error_message: str
    ) -> tuple[predict_v2_pb2.ModelStreamInferResponse, tuple]:
        """Backend protocol-level error frame; stats finished/finish_reason left None."""
        response = predict_v2_pb2.ModelStreamInferResponse(error_message=error_message)
        stats = (0, None, None, len(self.ctx.request_input_ids), 0, ())
        return response, stats
