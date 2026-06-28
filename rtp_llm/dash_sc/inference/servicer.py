"""DashSc gRPC servicer (aio) + real-inference bridge.

* :class:`DashScInferenceServicer` implements ``ModelStreamInfer`` (predict_v2.proto wire)
  as a ``grpc.aio``-native async generator.
* :func:`iter_real_model_stream_infer` awaits ``backend_visitor.enqueue`` and forwards the
  async stream chunk-by-chunk. No sync→async bridge — the whole path runs on one asyncio
  event loop (the one :class:`~rtp_llm.dash_sc.app.DashScApp` spins up).

Cancel propagation is now implicit: a gRPC peer RESET_STREAM raises ``asyncio.CancelledError``
inside the ``async for`` in the handler, which unwinds through the ``await
backend_visitor.enqueue`` / ``async for go in stream`` frames and cancels the backend
coroutine automatically.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional

import torch

from rtp_llm.config.exceptions import ExceptionType, FtRuntimeException
from rtp_llm.dash_sc.access_log import emit_access_log, emit_query_log
from rtp_llm.dash_sc.access_record import GrpcAccessRecord, to_optional_int
from rtp_llm.dash_sc.codec import (
    FINISH_REASON_ABORT,
    FINISH_REASON_LENGTH,
    FINISH_REASON_STOP_ENGINE_PARAM,
    FINISH_REASON_STOP_TIMEOUT,
    FINISH_REASON_USE_PARAMETER_STATUS,
    DashScParameterError,
    OtherParams,
    SamplingParams,
    _token_ids_list_from_generate_output,
    build_parameter_error_response,
    iter_fake_model_stream_infer,
    parse_dash_sc_grpc_request,
    prepend_to_generated_ids_tensor,
)
from rtp_llm.dash_sc.inference.response_emitter import EmitContext, ResponseEmitter
from rtp_llm.dash_sc.grpc_metrics import (
    report_arrival,
    report_chunk,
    report_frontend_rpc_done,
)
from rtp_llm.dash_sc.proto import predict_v2_pb2, predict_v2_pb2_grpc
from rtp_llm.dash_sc.repetition_monitor import RequestRepetitionMonitorConfig
from rtp_llm.frontend.request_id_generator import generate_request_id
from rtp_llm.server.request_headers import (
    extract_correlation_request_id,
    extract_request_headers,
    extract_trace_id,
)
from rtp_llm.utils.base_model_datatypes import GenerateInput, RequestInfo
from rtp_llm.utils.util import AtomicCounter

_INT32_MAX = 2_147_483_647
_FINISH_REASON_NOT_FINISHED = 2
_PARTIAL_RESPONSE_METADATA = (("x-dashscope-partialresponse", "true"),)

# Constants advertised by the lightweight metadata RPCs. Kept inline because
# the values are pure protocol labels (Triton/KServe v2 metadata) - they do
# not gate any logic and we never bump them in lockstep with engine version.
_SERVER_NAME = "dash_sc"
_SERVER_VERSION = "1"
_MODEL_VERSION = "1"
_MODEL_PLATFORM = "rtp_llm"

# FtRuntimeException buckets that map to a clean dashllm finish_reason (200 +
# explicit reason) instead of the gRPC error channel. Anything not in this map
# falls through to the generic backend-error path.
_FT_FINISH_REASON_MAP = {
    ExceptionType.GENERATE_TIMEOUT: FINISH_REASON_STOP_TIMEOUT,
    ExceptionType.ERROR_INPUT_FORMAT_ERROR: FINISH_REASON_STOP_ENGINE_PARAM,
    ExceptionType.NO_PROMPT_ERROR: FINISH_REASON_STOP_ENGINE_PARAM,
    ExceptionType.EMPTY_PROMPT_ERROR: FINISH_REASON_STOP_ENGINE_PARAM,
    ExceptionType.INVALID_PARAMS: FINISH_REASON_STOP_ENGINE_PARAM,
    ExceptionType.CANCELLED_ERROR: FINISH_REASON_ABORT,
}
_FT_LOG_LABELS = {
    ExceptionType.GENERATE_TIMEOUT: "generate timeout",
    ExceptionType.ERROR_INPUT_FORMAT_ERROR: "parameter error",
    ExceptionType.NO_PROMPT_ERROR: "parameter error",
    ExceptionType.EMPTY_PROMPT_ERROR: "parameter error",
    ExceptionType.INVALID_PARAMS: "parameter error",
    ExceptionType.CANCELLED_ERROR: "engine cancelled",
}


def _exception_metric_code(error_code: Any) -> str:
    code = int(error_code)
    try:
        return f"{code}_{ExceptionType.from_value(code)}"
    except ValueError:
        return str(code)


def _set_access_backend_error_code(access_agg: Any, e: BaseException) -> None:
    if access_agg is None:
        return
    raw_code = getattr(e, "rtp_error_code", None)
    if raw_code is None and isinstance(e, FtRuntimeException):
        raw_code = int(e.exception_type)
    if raw_code is None:
        return
    try:
        access_agg.backend_error_code = _exception_metric_code(raw_code)
    except (TypeError, ValueError):
        access_agg.backend_error_code = str(raw_code)


def stream_log_tag(*, request_id_numeric: int, trace_id: str) -> str:
    """Align with C++ ``GenerateStream::streamLogTag()`` for log correlation."""
    return f"request_id={request_id_numeric} trace_id={trace_id}"


def _headers_from_invocation_metadata(
    invocation_metadata: Optional[Any],
) -> dict[str, str]:
    metadata_headers = {
        str(key).lower(): value
        for key, value in invocation_metadata or ()
        if key is not None and value is not None
    }
    return extract_request_headers(metadata_headers)


async def _send_partial_response_metadata(context: Any) -> None:
    sender = getattr(context, "send_initial_metadata", None)
    if sender is None:
        return
    result = sender(_PARTIAL_RESPONSE_METADATA)
    if inspect.isawaitable(result):
        await result


def _optional_int_attr(obj: Any, attr: str) -> Optional[int]:
    try:
        value = getattr(obj, attr, None)
    except Exception:
        return None
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _derive_max_token_id(tokenizer: Any) -> Optional[int]:
    if tokenizer is None:
        return None
    try:
        size = len(tokenizer)
    except Exception:
        size = _optional_int_attr(tokenizer, "vocab_size") or 0
    return size - 1 if size > 0 else None


def _hf_tokenizer(tokenizer: Any) -> Any:
    return getattr(tokenizer, "tokenizer", tokenizer)


def _decode_env_tag(generate_env_config: Any, attr: str) -> str:
    """Read ``attr`` from generate_env_config and unescape literal ``\\n`` etc.

    No literal default here — ``GenerateEnvConfig`` is the single source of truth
    for tag defaults. Missing attribute or empty value returns "".
    """
    value = getattr(generate_env_config, attr, "") or ""
    return str(value).encode("utf-8").decode("unicode_escape")


def _encode_tag(tokenizer: Any, text: str) -> list[int]:
    hf_tok = _hf_tokenizer(tokenizer)
    if hf_tok is None or not text:
        return []
    return list(hf_tok.encode(text, add_special_tokens=False))


def _matched_echo_prefix_ids(
    input_ids_list: list[int], echo_prefix_ids: Optional[list[int]]
) -> list[int]:
    """Return the exact think-BOS ids already present at the input tail."""
    prefix_ids = list(echo_prefix_ids) if echo_prefix_ids else []
    if not prefix_ids:
        return []
    n = len(prefix_ids)
    if len(input_ids_list) >= n and list(input_ids_list[-n:]) == prefix_ids:
        return prefix_ids
    if n > 1 and input_ids_list and input_ids_list[-1] == prefix_ids[0]:
        return [prefix_ids[0]]
    return []


@dataclass(frozen=True)
class _ThinkRuntime:
    """Init-time-resolved think/dashllm snapshot read by every request.

    Built once in ``DashScInferenceServicer.__init__`` (or by a caller via
    :func:`build_think_runtime`) so the hot path skips repeated
    ``tokenizer.encode`` / vocab lookups. All fields are immutable
    ``tuple``/``int`` so the same instance is safely shared across concurrent
    requests.

    Fields:
      ``bos_tokens``         encode(think_start_tag), e.g. ``<think>\\n``
      ``eos_tokens``         encode(think_end_tag),   e.g. ``</think>\\n\\n``
      ``close_token_id``     first id of ``eos_tokens`` (the ``</think>`` token);
                             ``None`` when ``eos_tokens`` is empty
      ``eos_token_id``       tokenizer.eos_token_id; written to dashllm
                             ``stop_token_id`` response param
      ``max_token_id``       ``len(tokenizer) - 1``; written to dashllm
                             ``max_token_id`` response param
    """

    bos_tokens: tuple[int, ...] = ()
    eos_tokens: tuple[int, ...] = ()
    close_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    max_token_id: Optional[int] = None


def build_think_runtime(
    tokenizer: Any,
    generate_env_config: Any,
    model_type: Optional[str] = None,
    *,
    eos_token_id: Optional[int] = None,
    max_token_id: Optional[int] = None,
) -> _ThinkRuntime:
    """Pre-compute the per-startup think/dashllm snapshot.

    ``eos_token_id`` / ``max_token_id`` of ``None`` fall back to tokenizer-derived
    values; explicit values from the caller win.

    Returns a safe-empty runtime (all token tuples empty) when ``tokenizer`` or
    ``generate_env_config`` is ``None``, matching the "missing tokenizer"
    fallback shape the previous derive helpers produced. ``model_type`` is
    accepted for backwards-compat with call sites but no longer participates in
    runtime shape decisions.
    """
    del model_type  # unused
    eos_tid = (
        eos_token_id
        if eos_token_id is not None
        else _optional_int_attr(tokenizer, "eos_token_id")
    )
    max_tid = (
        max_token_id if max_token_id is not None else _derive_max_token_id(tokenizer)
    )
    if tokenizer is None or generate_env_config is None:
        return _ThinkRuntime(
            eos_token_id=eos_tid,
            max_token_id=max_tid,
        )
    think_start_tag = _decode_env_tag(generate_env_config, "think_start_tag")
    think_end_tag = _decode_env_tag(generate_env_config, "think_end_tag")
    bos_tokens = tuple(_encode_tag(tokenizer, think_start_tag))
    eos_tokens = tuple(_encode_tag(tokenizer, think_end_tag))
    close_token_id = int(eos_tokens[0]) if eos_tokens else None
    return _ThinkRuntime(
        bos_tokens=bos_tokens,
        eos_tokens=eos_tokens,
        close_token_id=close_token_id,
        eos_token_id=eos_tid,
        max_token_id=max_tid,
    )


def _make_generate_input(
    *,
    request_id: int,
    input_ids_list: list[int],
    generate_config: Any,
    invocation_metadata: Optional[Any],
    request_headers: Optional[dict[str, str]] = None,
) -> GenerateInput:
    headers = dict(request_headers or {})
    headers.update(_headers_from_invocation_metadata(invocation_metadata))
    trace_id = str(
        getattr(generate_config, "trace_id", "") or extract_trace_id(headers) or ""
    )
    return GenerateInput(
        request_id=request_id,
        token_ids=torch.tensor(input_ids_list, dtype=torch.int),
        mm_inputs=[],
        generate_config=generate_config,
        headers=headers,
        request_info=RequestInfo(
            trace_id=trace_id,
            request_id=extract_correlation_request_id(headers) or trace_id,
            source_role="dash",
        ),
    )


def _apply_request_overrides(
    generate_config: Any,
    sampling: SamplingParams,
    other: OtherParams,
    runtime: _ThinkRuntime,
) -> None:
    """Apply dash-sc request-level controls after env defaults.

    ``GenerateConfig.add_thinking_params`` seeds the config from process-level
    environment. DashScope-serving still sends per-request thinking, timeout,
    and priority controls; those explicit controls must win before enqueue.
    """
    request_max_think = sampling.max_new_think_tokens
    if request_max_think is None:
        request_max_think = other.max_new_think_tokens
    if request_max_think is not None:
        max_think = int(request_max_think)
        generate_config.max_thinking_tokens = _INT32_MAX if max_think < 0 else max_think
    # Only the selected budget disables thinking; ``max_think_length`` may
    # intentionally override a zero ``max_new_think_tokens`` alias.
    disable_by_budget = request_max_think == 0
    # DashLLM/sglang-compatible Dash requests stay in chat mode unless the
    # caller explicitly asks for thinking or a request-scoped think budget.
    disable_by_default = other.enable_thinking is None and request_max_think is None
    if other.enable_thinking is False or disable_by_budget or disable_by_default:
        generate_config.in_think_mode = False
        generate_config.max_thinking_tokens = 0
        if hasattr(generate_config, "thinking"):
            generate_config.thinking = False
    elif (other.enable_thinking is True or request_max_think is not None) and (
        getattr(generate_config, "end_think_token_ids", None) or runtime.eos_tokens
    ):
        generate_config.in_think_mode = True
        if not getattr(generate_config, "end_think_token_ids", None):
            generate_config.end_think_token_ids = list(runtime.eos_tokens)
        if hasattr(generate_config, "thinking"):
            generate_config.thinking = True
    if other.timeout_ms is not None:
        # Subtract a margin so the engine times out BEFORE the upstream gateway
        # sends RST_STREAM. This ensures the timeout surfaces as a normal
        # finish_reason=STOP_TIMEOUT response (200) rather than gRPC CANCELLED (5xx).
        margin_ms = max(2000, min(5000, int(other.timeout_ms * 0.15)))
        engine_timeout_ms = max(5000, int(other.timeout_ms) - margin_ms)
        generate_config.timeout_ms = engine_timeout_ms
        generate_config.ttft_timeout_ms = engine_timeout_ms
    if other.traffic_reject_priority is not None:
        generate_config.traffic_reject_priority = int(other.traffic_reject_priority)
    if other.reasoning_effort is not None:
        kwargs = dict(getattr(generate_config, "chat_template_kwargs", None) or {})
        kwargs["reasoning_effort"] = other.reasoning_effort
        generate_config.chat_template_kwargs = kwargs


# ----------------------------------------------------------------------------
# Real inference bridge: async backend enqueue -> aio gRPC async generator
# ----------------------------------------------------------------------------


async def iter_real_model_stream_infer(
    request,
    input_ids_list: list[int],
    sampling: SamplingParams,
    other: OtherParams,
    backend_visitor: Any,
    *,
    rtp_llm_request_id: int,
    echo_prefix_ids: Optional[list[int]] = None,
    extra_stop_word_ids: Optional[list[list[int]]] = None,
    invocation_metadata: Optional[Any] = None,
    tokenizer: Any = None,
    generate_env_config: Any = None,
    think_runtime: Optional[_ThinkRuntime] = None,
    access_agg: Any = None,
    yield_access_stats: bool = False,
) -> AsyncIterator[predict_v2_pb2.ModelStreamInferResponse]:
    """Run enqueue on ``backend_visitor`` and yield one proto per chunk as the backend streams.

    ``rtp_llm_request_id`` is the int64 used for ``GenerateInput.request_id`` and log tags;
    the upstream servicer generates it via ``generate_request_id`` (same snowflake scheme as
    the HTTP path). ``request.id`` (string) is preserved as the trace id.

    ``echo_prefix_ids`` is the auto-derived "thinking prefill" token id sequence. When
    non-empty and ``input_ids_list`` ends with it, the first non-empty ``generated_ids``
    chunk gets ``echo_prefix_ids`` prepended so downstream consumers that rely on the
    prefill-echo contract (dashllm-style) see the expected first token.

    ``extra_stop_word_ids`` is the per-startup snapshot of model-specific stop tokens
    (renderer-injected extras + env-supplied) the dash-sc path otherwise misses because
    upstream pre-tokenization bypasses the OpenAI endpoint. Contract: it MUST be
    pre-deduped (``_derive_stop_word_ids_list`` does this at startup) and is treated
    as read-only — the hot path shares inner-list references rather than copying.

    ``think_runtime`` is the init-time-resolved think/dashllm snapshot
    (:class:`_ThinkRuntime`). Caller (servicer) builds it once via
    :func:`build_think_runtime` so the hot path skips repeated tokenizer.encode
    calls. ``None`` means "no think state" (all dashllm limit params null).

    Hot-path layout: dashscope-serving doesn't ship ``stop_words_list`` per request,
    so 99% of calls hit the fast branch (empty ``existing``) and skip the dedup set
    + tuple hashing entirely. The slow branch only fires when a caller explicitly
    sets ``stop_words_list`` on the request.
    """
    trace_str = str(request.id)
    tag = stream_log_tag(request_id_numeric=rtp_llm_request_id, trace_id=trace_str)
    runtime = think_runtime if think_runtime is not None else _ThinkRuntime()
    logging.debug(
        "[DashScGrpc] [%s] real infer start: model_name=%s input_len=%s sampling=%s",
        tag,
        request.model_name,
        len(input_ids_list),
        sampling,
    )
    matched_echo_ids = _matched_echo_prefix_ids(input_ids_list, echo_prefix_ids)
    should_echo = bool(matched_echo_ids)
    echoed = False
    try:
        generate_config = sampling.to_generate_config(other=other)
        generate_config.trace_id = trace_str
        if generate_env_config is not None:
            try:
                hf_tok = _hf_tokenizer(tokenizer)
                if (
                    hf_tok is None
                    and getattr(generate_env_config, "think_end_token_id", -1) == -1
                ):
                    logging.warning(
                        "[DashScGrpc] [%s] skip add_thinking_params: tokenizer missing",
                        tag,
                    )
                else:
                    generate_config.add_thinking_params(hf_tok, generate_env_config)
            except Exception as e:
                logging.warning(
                    "[DashScGrpc] [%s] add_thinking_params failed: %s", tag, e
                )
        begin_think_tokens = list(runtime.bos_tokens or tuple(echo_prefix_ids or ()))
        if begin_think_tokens and hasattr(generate_config, "begin_think_token_ids"):
            generate_config.begin_think_token_ids = begin_think_tokens
        if runtime.eos_tokens and not getattr(
            generate_config, "end_think_token_ids", None
        ):
            generate_config.end_think_token_ids = list(runtime.eos_tokens)
        _apply_request_overrides(generate_config, sampling, other, runtime)
        if extra_stop_word_ids:
            existing = generate_config.stop_words_list
            if existing:
                # Slow path: request carries its own stops; dedup against them.
                seen = {tuple(w) for w in existing}
                for w in extra_stop_word_ids:
                    t = tuple(w)
                    if t not in seen:
                        existing.append(w)
                        seen.add(t)
            else:
                # Fast path: shallow-copy the startup snapshot. Outer copy keeps
                # any future engine-side mutation request-local; inner lists are
                # shared (snapshot is read-only by contract).
                generate_config.stop_words_list = list(extra_stop_word_ids)
        # All these are pre-resolved at servicer init via ``build_think_runtime``;
        # reading them here is O(1) and avoids per-request tokenizer.encode.
        eos_id = runtime.eos_token_id
        max_id = runtime.max_token_id
        think_close_token_id = runtime.close_token_id
        max_new_tokens = int(getattr(generate_config, "max_new_tokens", 0) or 0)
        cumulative_sent_ids: list[int] = []
        generate_think_token_num: Optional[int] = None
        generate_input = _make_generate_input(
            request_id=rtp_llm_request_id,
            input_ids_list=input_ids_list,
            generate_config=generate_config,
            invocation_metadata=invocation_metadata,
            request_headers=other.request_headers,
        )
        is_streaming = bool(getattr(generate_config, "is_streaming", True))
        logging.debug("[DashScGrpc] [%s] generate_input: %s", tag, generate_input)
        logging.info(
            "[DashScGrpc] [%s] ENTRY input_ids_len=%d head=%s tail=%s "
            "model_name=%s is_streaming=%s",
            tag,
            len(input_ids_list),
            input_ids_list[:8],
            input_ids_list[-4:] if len(input_ids_list) > 8 else None,
            getattr(request, "model_name", None),
            is_streaming,
        )
        request_shape = list(request.inputs[0].shape) if request.inputs else None
        emitter = ResponseEmitter(
            EmitContext(
                dash_sc_request_id=str(request.id),
                model_name=request.model_name,
                request_log_tag=tag,
                request_input_ids=input_ids_list,
                return_input_ids=other.return_input_ids,
                is_streaming=is_streaming,
                generate_config=generate_config,
                eos_token_id=eos_id,
                max_token_id=max_id,
                request_shape=request_shape,
            )
        )

        def _yield(pair):
            return pair if yield_access_stats else pair[0]

        chunk_idx = 0
        stream = await backend_visitor.enqueue(generate_input)
        async for go in stream:
            chunk_idx += 1
            logging.debug("[DashScGrpc] [%s] real infer chunk %s", tag, chunk_idx)
            if not go.generate_outputs:
                raise ValueError("empty generate_outputs in backend chunk")
            out_py = go.generate_outputs[0]
            generated_ids = _token_ids_list_from_generate_output(out_py)
            aux_info = getattr(out_py, "aux_info", None)
            prompt_token_num = (
                int(aux_info.input_len) if aux_info is not None else len(input_ids_list)
            )
            prompt_cached_token_num = (
                int(aux_info.reuse_len) if aux_info is not None else 0
            )
            if access_agg is not None and aux_info is not None and aux_info.role_addrs:
                # model_rpc_client copies the final submitted role_addrs here.
                access_agg.record_role_addrs(aux_info.role_addrs, phase="phase1")
            if not generated_ids and not out_py.finished:
                yield _yield(
                    emitter.empty_chunk(
                        go,
                        prompt_token_num=prompt_token_num,
                        prompt_cached_token_num=prompt_cached_token_num,
                    )
                )
                continue
            ids_for_accounting = generated_ids
            if should_echo and not echoed and generated_ids:
                ids_for_accounting = matched_echo_ids + generated_ids
            # Single-phase thinking: when a ``</think>`` close token shows up
            # in the first chunk that contains one, snapshot the cumulative
            # think-token count for the response param. Content tokens after
            # close stay in the same stream.
            if generate_think_token_num is None and think_close_token_id is not None:
                for offset, token_id in enumerate(ids_for_accounting):
                    if token_id == think_close_token_id:
                        generate_think_token_num = (
                            len(cumulative_sent_ids) + offset + 1
                        )
                        break
            cumulative_sent_ids.extend(ids_for_accounting)
            finish_reason_override = None
            if (
                out_py.finished
                and max_new_tokens > 0
                and len(cumulative_sent_ids) >= max_new_tokens
            ):
                finish_reason_override = FINISH_REASON_LENGTH
            response_finished = bool(out_py.finished)
            response_finish_reason = (
                finish_reason_override
                if finish_reason_override is not None
                else (0 if response_finished else _FINISH_REASON_NOT_FINISHED)
            )
            response, stats = emitter.chunk(
                go,
                ids_for_accounting=ids_for_accounting,
                response_finished=response_finished,
                response_finish_reason=response_finish_reason,
                prompt_token_num=prompt_token_num,
                prompt_cached_token_num=prompt_cached_token_num,
                generate_think_token_num=generate_think_token_num,
                finish_reason_override=finish_reason_override,
            )
            if should_echo and not echoed and generated_ids:
                if prepend_to_generated_ids_tensor(
                    response.infer_response, matched_echo_ids
                ):
                    echoed = True
            yield (response, stats) if yield_access_stats else response
        if chunk_idx:
            logging.debug(
                "[DashScGrpc] [%s] real infer done: output_chunks=%s",
                tag,
                chunk_idx,
            )
        if chunk_idx == 0:
            logging.warning("[DashScGrpc] [%s] empty outputs_list", tag)
            yield _yield(emitter.error("empty outputs_list from backend"))
            return
    except FtRuntimeException as e:
        ft_finish_reason = _FT_FINISH_REASON_MAP.get(e.exception_type)
        if ft_finish_reason is not None:
            log_fn = (
                logging.info
                if e.exception_type == ExceptionType.CANCELLED_ERROR
                else logging.warning
            )
            log_fn("[DashScGrpc] [%s] %s: %s", tag, _FT_LOG_LABELS[e.exception_type], e)
            yield _yield(emitter.finish_reason_done(ft_finish_reason))
        else:
            _set_access_backend_error_code(access_agg, e)
            logging.exception("[DashScGrpc] [%s] engine error: %s", tag, e)
            yield _yield(emitter.error(f"{type(e).__name__}: {e}"))
    except Exception as e:
        logging.exception("[DashScGrpc] [%s] enqueue failed: %s", tag, e)
        # Prefix with exception class name so status.classify_error_message
        # maps it to a bounded error_code tag (e.g. BACKEND_RuntimeError).
        yield _yield(emitter.error(f"{type(e).__name__}: {e}"))


# ----------------------------------------------------------------------------
# gRPC servicer (ModelStreamInfer entry)
# ----------------------------------------------------------------------------


class DashScInferenceServicer(predict_v2_pb2_grpc.GRPCInferenceServiceServicer):
    """ModelStreamInfer: fake mode (mock) or real mode (``backend_visitor.enqueue``).

    ``ip`` / ``port`` / ``server_id`` derive the snowflake-style ``GenerateInput.request_id``
    via :func:`generate_request_id` — same scheme as the HTTP path in ``FrontendServer``, so
    the backend sees a single request_id generation policy. ``port`` should be the dash_sc
    gRPC listening port. The per-servicer sequence counter is intentionally independent of
    ``FrontendServer._global_controller``.
    """

    def __init__(
        self,
        backend_visitor=None,
        *,
        ip: str = "",
        port: int = 0,
        server_id: str = "",
        echo_prefix_ids: Optional[list[int]] = None,
        extra_stop_word_ids: Optional[list[list[int]]] = None,
        tokenizer: Any = None,
        generate_env_config: Any = None,
        think_runtime: Optional[_ThinkRuntime] = None,
        rank_id: Optional[int] = None,
        repetition_monitor_config: Optional[RequestRepetitionMonitorConfig] = None,
    ):
        self._backend_visitor = backend_visitor
        self._ip = ip
        self._port = port
        # Raw snowflake string seed for ``generate_request_id`` (request_id
        # generation needs the original string, not the log int below).
        self._snowflake_server_id = server_id
        self._echo_prefix_ids = list(echo_prefix_ids) if echo_prefix_ids else []
        self._extra_stop_word_ids = (
            [list(w) for w in extra_stop_word_ids] if extra_stop_word_ids else []
        )
        self._tokenizer = tokenizer
        self._generate_env_config = generate_env_config
        # Empty runtime is a safe default — all dashllm limit params null.
        # Production callers (``DashScApp``) pre-build via ``build_think_runtime``
        # so the per-request hot path is allocation-free.
        self._think_runtime = (
            think_runtime if think_runtime is not None else _ThinkRuntime()
        )
        self._seq_counter = AtomicCounter()
        # Access-log identity, injected at construction (``DashScApp`` /
        # ``__main__`` own the rank/server identity). The two ids are the only
        # state the log + metric projections need; ``server_id`` arrives as the
        # snowflake string, coerced to ``Optional[int]`` once here. The kmonitor
        # tag dict is memoized per (rank, server) in ``grpc_metrics``, so the
        # per-chunk hot path never re-stringifies them. The repetition monitor
        # config lives only on this inference path, not the transparent proxy.
        self._rank_id = rank_id
        self._server_id = to_optional_int(server_id)
        self._rep_cfg = repetition_monitor_config or RequestRepetitionMonitorConfig()

    def _record_and_report_chunk(
        self,
        record: GrpcAccessRecord,
        resp,
        *,
        delta_len: Optional[int] = None,
        finished: Optional[bool] = None,
        finish_reason: Optional[int] = None,
        prompt_token_num: Optional[int] = None,
        prompt_cached_token_num: Optional[int] = None,
    ) -> None:
        """Capture the frame and fan out per-chunk metrics (records, no log)."""
        is_first, now = record.record_response_chunk(resp)
        if prompt_token_num is not None and record.backend_input_len is None:
            record.backend_input_len = prompt_token_num
        if (
            prompt_cached_token_num is not None
            and record.prompt_cached_token_num is None
        ):
            record.prompt_cached_token_num = prompt_cached_token_num
        if finish_reason is not None:
            record.finish_reason = finish_reason
        if finished is not None:
            record.finished = finished
        if delta_len is not None:
            if delta_len:
                record.output_len += delta_len
                record.token_frame_count += 1
                record.max_tokens_per_frame = max(
                    record.max_tokens_per_frame, delta_len
                )
                if delta_len > 1:
                    record.multi_token_frame_count += 1
                if record.first_token_ts is None:
                    record.first_token_ts = now
                    record.first_token_frame_len = delta_len
                record.last_token_ts = now
            else:
                record.empty_frame_count += 1
        is_terminal = finished is True or (
            finish_reason is not None and finish_reason != _FINISH_REASON_NOT_FINISHED
        )
        if is_terminal and not record.terminal_seen:
            record.terminal_seen = True
            record.terminal_ts = now
            if not delta_len:
                record.finished_only_frame_count += 1
        report_chunk(
            record,
            rank_id=self._rank_id,
            server_id=self._server_id,
            is_first=is_first,
            now=now,
        )

    async def close(self) -> None:
        """Hook for teardown; currently holds no resources (backend_visitor is owned by
        the caller, sequence counter is in-memory). Kept so future handles can be flushed
        here without changing the call-site in ``DashScGrpcServer.stop``.
        """

    def _next_rtp_llm_request_id(self) -> int:
        sequence = self._seq_counter.increment() % 4096  # 12 bits
        return generate_request_id(
            self._ip, self._port, self._snowflake_server_id, sequence
        )

    async def ModelStreamInfer(self, request_iterator, context):
        # Self-managed access-log lifecycle (the shared interceptor is gone).
        # Create/arrival/query go first — before any inbound frame — so a
        # frame-less RPC (peer closed before sending) still reports arrival and
        # produces an access line via the ``finally`` below.
        record = GrpcAccessRecord.create(
            context,
            "ModelStreamInfer",
            "bidi_stream",
            raw_mode=False,
            repetition_monitor_config=self._rep_cfg,
        )
        emit_query_log(record, rank_id=self._rank_id, server_id=self._server_id)
        report_arrival(rank_id=self._rank_id, server_id=self._server_id)
        exc: Optional[BaseException] = None
        try:
            try:
                invocation_metadata = context.invocation_metadata()
            except Exception:
                invocation_metadata = ()
            partial_metadata_sent = False
            first_request = True
            async for request in request_iterator:
                record.req_count += 1
                logging.debug(
                    "[DashScGrpc] ModelInferRequest: id=%s model_name=%s",
                    request.id,
                    request.model_name,
                )
                try:
                    input_ids_list, sampling, other = parse_dash_sc_grpc_request(
                        request
                    )
                except DashScParameterError as e:
                    if first_request:
                        record.record_request_frame(request)
                        record.mark_request_done("eof")
                        first_request = False
                    resp = build_parameter_error_response(str(request.id), str(e))
                    self._record_and_report_chunk(
                        record,
                        resp,
                        delta_len=0,
                        finished=True,
                        finish_reason=FINISH_REASON_USE_PARAMETER_STATUS,
                    )
                    yield resp
                    return
                if input_ids_list is None:
                    if first_request:
                        record.record_request_frame(request)
                        record.mark_request_done("eof")
                        first_request = False
                    resp = build_parameter_error_response(
                        str(request.id),
                        "input_ids not found or raw_input_contents mismatch",
                    )
                    self._record_and_report_chunk(
                        record,
                        resp,
                        delta_len=0,
                        finished=True,
                        finish_reason=FINISH_REASON_USE_PARAMETER_STATUS,
                    )
                    yield resp
                    return
                if first_request:
                    # Hand the record the payload we just parsed so it does not
                    # decode the same request proto again (the input_ids tensor
                    # is large for long context).
                    record.capture_structured_request(
                        request,
                        input_ids=input_ids_list,
                        sampling=sampling,
                        other=other,
                    )
                    record.mark_request_done("eof")
                    first_request = False
                if (
                    not partial_metadata_sent
                    and other is not None
                    and other.timeout_ms is not None
                ):
                    await _send_partial_response_metadata(context)
                    partial_metadata_sent = True

                if sampling is not None and sampling.max_new_tokens <= 0:
                    param_name = (
                        "max_completion_tokens"
                        if getattr(
                            sampling, "max_new_tokens_from_completion_alias", False
                        )
                        else "max_new_tokens"
                    )
                    resp = build_parameter_error_response(
                        str(request.id),
                        f"invalid {param_name}: {sampling.max_new_tokens}; must be greater than 0",
                    )
                    self._record_and_report_chunk(
                        record,
                        resp,
                        delta_len=0,
                        finished=True,
                        finish_reason=FINISH_REASON_USE_PARAMETER_STATUS,
                    )
                    yield resp
                    return

                if self._backend_visitor is None:
                    fake_generated_ids = [x + 100 for x in input_ids_list]
                    for resp in iter_fake_model_stream_infer(
                        request, input_ids_list, sampling.top_k
                    ):
                        record.record_generated_ids(fake_generated_ids)
                        self._record_and_report_chunk(
                            record,
                            resp,
                            delta_len=len(fake_generated_ids),
                            finished=True,
                            finish_reason=0,
                        )
                        yield resp
                    return
                else:
                    async for resp, stats in iter_real_model_stream_infer(
                        request,
                        input_ids_list,
                        sampling,
                        other,
                        self._backend_visitor,
                        rtp_llm_request_id=self._next_rtp_llm_request_id(),
                        echo_prefix_ids=self._echo_prefix_ids,
                        extra_stop_word_ids=self._extra_stop_word_ids,
                        invocation_metadata=invocation_metadata,
                        tokenizer=self._tokenizer,
                        generate_env_config=self._generate_env_config,
                        think_runtime=self._think_runtime,
                        access_agg=record,
                        yield_access_stats=True,
                    ):
                        (
                            delta_len,
                            finished,
                            finish_reason,
                            prompt_token_num,
                            prompt_cached_token_num,
                            generated_ids_for_log,
                        ) = stats
                        record.record_generated_ids(generated_ids_for_log)
                        self._record_and_report_chunk(
                            record,
                            resp,
                            delta_len=delta_len,
                            finished=finished,
                            finish_reason=finish_reason,
                            prompt_token_num=prompt_token_num,
                            prompt_cached_token_num=prompt_cached_token_num,
                        )
                        yield resp
                    return
            if first_request:
                record.mark_request_done("eof")
        except BaseException as e:
            exc = e
            raise
        finally:
            end_ts = record.resolve_status(context, exc)
            # Log first, metrics second — a kmonitor hiccup must never delay or
            # drop the access record (user-mandated ordering).
            emit_access_log(
                record,
                rank_id=self._rank_id,
                server_id=self._server_id,
                end_ts=end_ts,
            )
            report_frontend_rpc_done(
                record,
                rank_id=self._rank_id,
                server_id=self._server_id,
                status=record.status,
            )

    # ------------------------------------------------------------------
    # Lightweight Triton/KServe v2 health + discovery RPCs.
    #
    # These do not touch the inference data plane: ServerLive always reports
    # True (process is up), ServerReady / ModelReady mirror whether a backend
    # visitor has been wired in (fake mode -> still True so smoke clients can
    # probe a standalone server). Metadata RPCs return the static protocol
    # labels DashSc advertises (input/output schemas are not exposed because
    # the request shape is dash-sc specific, not Triton-tensor specific).
    # ------------------------------------------------------------------
    async def ServerLive(self, request, context):
        return predict_v2_pb2.ServerLiveResponse(live=True)

    async def ServerReady(self, request, context):
        return predict_v2_pb2.ServerReadyResponse(ready=True)

    async def ModelReady(self, request, context):
        return predict_v2_pb2.ModelReadyResponse(ready=True)

    async def ServerMetadata(self, request, context):
        return predict_v2_pb2.ServerMetadataResponse(
            name=_SERVER_NAME,
            version=_SERVER_VERSION,
            extensions=[],
        )

    async def ModelMetadata(self, request, context):
        return predict_v2_pb2.ModelMetadataResponse(
            name=request.name or _SERVER_NAME,
            versions=[_MODEL_VERSION],
            platform=_MODEL_PLATFORM,
            inputs=[],
            outputs=[],
        )
