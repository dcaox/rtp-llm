"""Proto builders / decoders shared across dash_sc tests.

* ``_add_tensor`` — append an input tensor + raw bytes to a
  ``ModelInferRequest``. Identical bodies were duplicated in
  ``codec_test.py`` (``_add_tensor``) and ``inference/servicer_test.py``
  (``_add_input_tensor``); the latter is now an alias re-exported below.

* ``_make_request`` / ``_make_response`` — minimal proxy_servicer_test request
  + streaming response builders.

* ``_unpack_int32_le`` — INT32 raw_output_contents -> ``list[int]`` decoder
  used by both servicer_test and codec_test (and the smoke tests).
"""

from __future__ import annotations

import struct

from rtp_llm.dash_sc.proto import predict_v2_pb2


def _add_tensor(
    req: predict_v2_pb2.ModelInferRequest,
    name: str,
    datatype: str,
    shape: list[int],
    raw: bytes,
) -> None:
    inp = req.inputs.add()
    inp.name = name
    inp.datatype = datatype
    inp.shape[:] = shape
    req.raw_input_contents.append(raw)


# servicer_test originally named this ``_add_input_tensor``; keep the alias so
# callers can migrate either name to the support module without a rename.
_add_input_tensor = _add_tensor


def _make_request(
    model_name: str = "test_model", id: str = "test_id"
) -> predict_v2_pb2.ModelInferRequest:
    """Create a minimal ``ModelInferRequest`` for proxy/servicer tests."""
    req = predict_v2_pb2.ModelInferRequest()
    req.model_name = model_name
    req.id = id
    inp = req.inputs.add()
    inp.name = "input_ids"
    inp.datatype = "INT32"
    inp.shape.append(2)
    req.raw_input_contents.append(struct.pack("<2i", 1, 2))
    return req


def _make_response() -> predict_v2_pb2.ModelStreamInferResponse:
    """Create a minimal ``ModelStreamInferResponse`` for proxy/servicer tests."""
    resp = predict_v2_pb2.ModelStreamInferResponse()
    infer = resp.infer_response
    out = infer.outputs.add()
    out.name = "output"
    out.datatype = "INT32"
    out.shape.append(1)
    infer.raw_output_contents.append(struct.pack("<i", 42))
    return resp


def _unpack_int32_le(raw: bytes) -> list[int]:
    if not raw:
        return []
    return list(struct.unpack("<%di" % (len(raw) // 4), raw))
