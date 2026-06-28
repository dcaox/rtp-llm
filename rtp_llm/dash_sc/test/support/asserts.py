"""Response-shape assertions + replay helpers shared across dash_sc tests."""

from __future__ import annotations

import json
import struct
from typing import Iterable, Sequence

from rtp_llm.dash_sc.test.support.dsv4 import _gen_ids


def replay_responses(
    record,
    responses: Sequence,
    *,
    generated_ids: Iterable[Sequence[int]] | None = None,
    finish_reasons: Iterable[int | None] | None = None,
    finished_flags: Iterable[bool | None] | None = None,
    cached_overrides: Iterable[int | None] | None = None,
) -> None:
    """Replay ``responses`` through ``record``, mirroring servicer accounting.

    Each list (``generated_ids``/``finish_reasons``/``finished_flags``/
    ``cached_overrides``) is positional with ``responses``; ``None`` values are
    skipped. ``record.record_response_chunk`` is invoked for every response so
    timestamps + frame counters move forward.
    """
    gen_iter = list(generated_ids) if generated_ids is not None else [None] * len(responses)
    fr_iter = list(finish_reasons) if finish_reasons is not None else [None] * len(responses)
    fin_iter = list(finished_flags) if finished_flags is not None else [None] * len(responses)
    cache_iter = (
        list(cached_overrides) if cached_overrides is not None else [None] * len(responses)
    )

    for resp, ids, fr, finished, cached in zip(
        responses, gen_iter, fr_iter, fin_iter, cache_iter
    ):
        if ids is not None:
            record.record_generated_ids(list(ids))
        _, now = record.record_response_chunk(resp)
        if cached is not None and record.prompt_cached_token_num is None:
            record.prompt_cached_token_num = cached
        if fr is not None:
            record.finish_reason = fr
        if finished is not None:
            record.finished = finished
        delta_len = len(ids) if ids is not None else 0
        record.output_len += delta_len
        record.token_frame_count += 1
        record.max_tokens_per_frame = max(record.max_tokens_per_frame, delta_len)
        if delta_len > 1:
            record.multi_token_frame_count += 1
        if record.first_token_ts is None:
            record.first_token_ts = now
            record.first_token_frame_len = delta_len
        record.last_token_ts = now
        if finished and not record.terminal_seen:
            record.terminal_seen = True
            record.terminal_ts = now


def _finish_reason(chunk) -> int | None:
    infer = chunk.infer_response
    for i, out in enumerate(infer.outputs):
        if out.name == "finish_reason":
            return int(struct.unpack("<q", infer.raw_output_contents[i])[0])
    return None


def _assert_parameter_error_response(
    testcase, resp, expected_message_part: str
) -> None:
    testcase.assertFalse(resp.error_message)
    infer = resp.infer_response
    testcase.assertEqual(infer.parameters["status_code"].int64_param, 400)
    testcase.assertEqual(
        infer.parameters["status_name"].string_param,
        "InvalidParameter",
    )
    testcase.assertIn(
        expected_message_part,
        infer.parameters["status_message"].string_param,
    )
    payload = json.loads(infer.parameters["__messages__"].string_param)
    header = payload["header"]
    testcase.assertEqual(header["status_code"], 400)
    testcase.assertEqual(header["status_name"], "InvalidParameter")
    testcase.assertEqual(
        header["status_message"],
        infer.parameters["status_message"].string_param,
    )
    testcase.assertTrue(header["finished"])
    testcase.assertEqual(_finish_reason(resp), 1000)
    testcase.assertEqual(_gen_ids(resp), [])
