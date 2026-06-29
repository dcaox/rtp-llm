import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch


def _iter_model_inputs_dumps(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(path.rglob("*.pt"), key=lambda p: str(p.relative_to(path)))


def _runfile_path(relative_path: str) -> str:
    test_srcdir = Path(os.environ["TEST_SRCDIR"])
    workspace = os.environ.get("TEST_WORKSPACE", "rtp_llm")
    candidates = [
        test_srcdir / workspace / relative_path,
        test_srcdir / relative_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"runfile not found: {relative_path}")


def _validate_model_inputs_dump(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    expected_keys = {
        "trace_ids",
        "combo_tokens",
        "input_lengths",
        "sequence_lengths",
        "lm_output_indexes",
        "prefix_lengths",
        "sequence_lengths_plus_1",
        "combo_tokens_type_ids",
        "combo_position_ids",
        "last_hidden_states",
        "attention_mask",
        "kv_cache_block_id",
        "kv_cache_layer_to_group",
        "kv_cache_group_types",
        "kv_cache_update_mapping",
        "request_id",
        "request_pd_separation",
        "kv_block_stride_bytes",
        "kv_scale_stride_bytes",
        "seq_size_per_block",
        "kernel_seq_size_per_block",
        "pd_separation",
        "decode_entrance",
        "use_opaque_kv_cache_store",
        "need_all_logits",
        "need_all_hidden_states",
        "need_moe_gating",
        "warmup",
        "skip_run",
        "is_fake_stream",
        "is_target_verify",
    }
    assert set(payload.keys()) == expected_keys
    assert payload["combo_tokens"].tolist() == [11, 12, 13]
    assert payload["last_hidden_states"] is None
    assert payload["attention_mask"] is None
    assert tuple(payload["kv_cache_block_id"].shape) == (1, 1, 2)
    return payload


class ModelInputsLoggerReplayTest(unittest.TestCase):
    def test_generated_dump_can_be_loaded_by_torch(self) -> None:
        tool = _runfile_path("rtp_llm/cpp/models/test/model_inputs_logger_dump_tool")
        with tempfile.TemporaryDirectory() as temp_dir:
            subprocess.check_call([tool, temp_dir, "2"])
            dump_dir = Path(temp_dir) / "model_inputs_r2_s3"
            dumps = sorted(dump_dir.glob("model_inputs_r2_s3_*.pt"))
            self.assertEqual(2, len(dumps))
            payload = _validate_model_inputs_dump(dumps[0])
            self.assertEqual(["trace-a", "trace-b"], payload["trace_ids"])

    def test_optional_external_dump_replay(self) -> None:
        replay_path = os.environ.get("MODEL_INPUTS_DUMP_PATH")
        if not replay_path:
            self.skipTest("MODEL_INPUTS_DUMP_PATH is not set")

        path = Path(replay_path)
        dumps = _iter_model_inputs_dumps(path)
        self.assertGreater(len(dumps), 0)
        for dump in dumps:
            torch.load(dump, map_location="cpu", weights_only=False)


if __name__ == "__main__":
    unittest.main()
