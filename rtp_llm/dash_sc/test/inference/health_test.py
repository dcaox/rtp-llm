"""In-process gRPC smoke for the DashSc health + metadata RPCs.

Spins up a real ``grpc.aio.Server`` fronting a fresh
:class:`DashScInferenceServicer` (no backend visitor wired -- these RPCs do
not touch the inference data plane) and drives each lightweight RPC through
a real ``grpc.aio.insecure_channel`` stub.

One ``test_*`` per RPC; the test asserts the response's key field(s) rather
than the whole proto so future additions to the response message (e.g.
extensions) don't have to update the fixtures.
"""

from __future__ import annotations

import socket
import unittest

import grpc

from rtp_llm.dash_sc.inference.servicer import DashScInferenceServicer
from rtp_llm.dash_sc.proto import predict_v2_pb2, predict_v2_pb2_grpc
from rtp_llm.dash_sc.server import DashScGrpcServer


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class DashScHealthRpcTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        # Health RPCs don't touch the engine -- backend_visitor stays None.
        # The servicer's other state (tokenizer, think runtime, ...) is also
        # unused on this path so we leave it at its default.
        self._servicer = DashScInferenceServicer()
        self._server = DashScGrpcServer()
        self._port = _free_port()
        await self._server.start(
            port=self._port, servicer=self._servicer, server_id="0"
        )
        self._channel = grpc.aio.insecure_channel(f"127.0.0.1:{self._port}")
        self._stub = predict_v2_pb2_grpc.GRPCInferenceServiceStub(self._channel)

    async def asyncTearDown(self) -> None:
        await self._channel.close()
        if self._server._server is not None:
            await self._server._server.stop(None)

    async def test_server_live(self) -> None:
        resp = await self._stub.ServerLive(predict_v2_pb2.ServerLiveRequest())
        self.assertTrue(resp.live)

    async def test_server_ready(self) -> None:
        resp = await self._stub.ServerReady(predict_v2_pb2.ServerReadyRequest())
        self.assertTrue(resp.ready)

    async def test_model_ready(self) -> None:
        resp = await self._stub.ModelReady(
            predict_v2_pb2.ModelReadyRequest(name="dash_sc", version="1")
        )
        self.assertTrue(resp.ready)

    async def test_server_metadata(self) -> None:
        resp = await self._stub.ServerMetadata(
            predict_v2_pb2.ServerMetadataRequest()
        )
        self.assertEqual(resp.name, "dash_sc")
        self.assertNotEqual(resp.version, "")
        # extensions is a repeated string; we don't advertise any yet.
        self.assertEqual(list(resp.extensions), [])

    async def test_model_metadata_default_name(self) -> None:
        # Empty request.name -> server falls back to the configured name.
        resp = await self._stub.ModelMetadata(
            predict_v2_pb2.ModelMetadataRequest()
        )
        self.assertEqual(resp.name, "dash_sc")
        self.assertEqual(list(resp.versions), ["1"])
        self.assertEqual(resp.platform, "rtp_llm")
        self.assertEqual(list(resp.inputs), [])
        self.assertEqual(list(resp.outputs), [])

    async def test_model_metadata_custom_name(self) -> None:
        # Caller-provided name is echoed back verbatim.
        resp = await self._stub.ModelMetadata(
            predict_v2_pb2.ModelMetadataRequest(name="qwen2", version="1")
        )
        self.assertEqual(resp.name, "qwen2")
        self.assertEqual(list(resp.versions), ["1"])
        self.assertEqual(resp.platform, "rtp_llm")


if __name__ == "__main__":
    unittest.main()
