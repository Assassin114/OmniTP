"""serve/test_o14_batch_ipc.py - O-14 server batch defaults (--batch > 1) and long-prompt binary IPC protocol.

    python -m unittest serve.test_o14_batch_ipc -v
"""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "terminal"))
import serve.server as server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402
from serve.server_parts import base as server_base  # noqa: E402


class FakeBinaryPipe:
    """Mimics subprocess TextIOWrapper(BufferedWriter) with both text writes and .buffer raw writes."""

    def __init__(self):
        self.buffer = io.BytesIO()

    def write(self, text: str) -> int:
        data = text.encode("utf-8")
        self.buffer.write(data)
        return len(text)

    def flush(self) -> None:
        self.buffer.flush()

    def getvalue(self) -> bytes:
        return self.buffer.getvalue()


class BatchDefaultsTest(unittest.TestCase):
    def test_batch_scheduling_stays_opt_in(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            e1 = StrataEngine("omnitp", ["--batch", "1"], lazy=True, env={})
            self.assertEqual(e1._coalesce_prefill(), 0)
            self.assertEqual(e1._coalesce_wait_ms(), 0)
            self.assertEqual(e1._admit_short_first(), 0)

            e4 = StrataEngine("omnitp", ["--batch", "4"], lazy=True, env={})
            self.assertEqual(e4._coalesce_prefill(), 0)
            self.assertEqual(e4._coalesce_wait_ms(), 0)
            self.assertEqual(e4._admit_short_first(), 0)

    def test_explicit_zero_env_overrides_batch_defaults_for_ablation(self):
        env = {
            "STRATA_COALESCE_PREFILL": "0",
            "STRATA_COALESCE_WAIT_MS": "0",
            "STRATA_ADMIT_SHORT_FIRST": "0",
            "STRATA_IPC_BINARY_PROMPT": "0",
        }
        e4 = StrataEngine("omnitp", ["--batch", "4"], lazy=True, env=env)
        self.assertEqual(e4._coalesce_prefill(), 0)
        self.assertEqual(e4._coalesce_wait_ms(), 0)
        self.assertEqual(e4._admit_short_first(), 0)
        e4.info = {"bin_prompt": 1}
        self.assertFalse(e4._use_binary_prompt(16384))

    def test_resolve_batch_defaults_helper(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                server_base.resolve_batch_defaults(1, env={}),
                {"coalesce_prefill": 0, "coalesce_wait_ms": 0, "admit_short_first": 0},
            )
            self.assertEqual(
                server_base.resolve_batch_defaults(4, env={}),
                {"coalesce_prefill": 0, "coalesce_wait_ms": 0, "admit_short_first": 0},
            )

    def test_omnitp_config_templates_carry_o14_env_defaults(self):
        for name in ("omnitp-win.json", "omnitp-linux.json"):
            cfg = json.loads((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))
            env = cfg.get("env", {})
            self.assertNotIn("STRATA_COALESCE_PREFILL", env, name)
            self.assertNotIn("STRATA_COALESCE_WAIT_MS", env, name)
            self.assertNotIn("STRATA_ADMIT_SHORT_FIRST", env, name)
            self.assertEqual(env.get("STRATA_IPC_BINARY_PROMPT"), "1", name)

    def test_short_leader_does_not_wait_for_long_pre_read(self):
        engine = StrataEngine("omnitp", ["--batch", "4"], lazy=True, env={
            "STRATA_COALESCE_PREFILL": "4", "STRATA_COALESCE_WAIT_MS": "0", "STRATA_ADMIT_SHORT_FIRST": "512"})
        engine.info = {"bco": 1}
        engine.slot_cv = threading.Condition()
        engine.slot_busy = [False] * 4
        engine.slot_claims = set()
        engine.slot_held = [[] for _ in range(4)]
        engine.arrivals = []
        engine.wait_lens = [[n, 0, True, [1] * n, SimpleNamespace()] for n in (8192, 100)]
        engine.pick_slot = mock.Mock(return_value=1)
        engine._send_prompt = mock.Mock()
        engine._coalesce(SimpleNamespace(), [2] * 120)
        engine._send_prompt.assert_called_once_with("BCO 1", [1] * 100)

    def test_bco_capability_gate_protects_legacy_engines(self):
        legacy = StrataEngine("strata", ["--batch", "4"], lazy=True, env={})
        legacy.info = {"engine": "0.1.39", "batch_slots": 4}
        self.assertFalse(legacy._bco_supported())
        sfnx = StrataEngine("omnitp", ["--batch", "4"], lazy=True, env={})
        sfnx.info = {"engine": "sfnx", "bco": 1, "bin_prompt": 1, "batch_slots": 4}
        self.assertTrue(sfnx._bco_supported())
        native = StrataEngine("strata", ["--batch", "4"], lazy=True, env={})
        native.info = {"engine": "0.1.74", "prefill_chunk": 4096, "batch_slots": 4}
        self.assertFalse(native._bco_supported())
        legacy.inkling_engine = True
        legacy.info = {"bco": "0", "bin_prompt": "0"}
        self.assertFalse(legacy._bco_supported())
        self.assertFalse(legacy._use_binary_prompt(16384))


class BinaryPromptIpcTest(unittest.TestCase):
    def _make_engine(self, bin_prompt: bool = True, env: dict | None = None):
        e = StrataEngine("omnitp", ["--batch", "4"], lazy=True, env=env if env is not None else {})
        e.info = {"bin_prompt": 1} if bin_prompt else {}
        e.wlock = threading.Lock()
        e.proc = SimpleNamespace(stdin=FakeBinaryPipe())
        return e

    def test_binary_prompt_length_limit(self):
        e = self._make_engine()
        self.assertTrue(e._use_binary_prompt(4_194_304))
        self.assertFalse(e._use_binary_prompt(4_194_305))

    def test_binary_prompt_rejects_out_of_range_tokens_before_writing(self):
        e = self._make_engine()
        for token in (-2**31 - 1, 2**31):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "int32"):
                e._send_prompt("GEN 16", [0] * 8191 + [token])
            self.assertEqual(e.proc.stdin.getvalue(), b"")

    def test_short_prompt_stays_csv(self):
        e = self._make_engine(bin_prompt=True)
        ids = [1, 2, 3, 248045]
        e._send_prompt("GEN 16", ids)
        self.assertEqual(e.proc.stdin.getvalue(), b"GEN 16 1,2,3,248045\n")

    def test_long_prompt_uses_binary_frame_when_supported(self):
        e = self._make_engine(bin_prompt=True)
        # Include tricky byte values (0, 10=\n, 13=\r, 26=Ctrl+Z, 248319) inside an 8192-token prompt
        ids = [0, 10, 13, 26, 248319] + [(i * 31) % 248320 for i in range(8192 - 5)]
        e._send_prompt("BGEN 2 128 temperature=0.6", ids)
        raw = e.proc.stdin.getvalue()
        header, payload = raw.split(b"\n", 1)
        self.assertEqual(header, b"BGEN 2 128 temperature=0.6 @bin:8192")
        self.assertEqual(len(payload), 8192 * 4)
        decoded = list(struct.unpack("<8192i", payload))
        self.assertEqual(decoded, ids)

    def test_long_prompt_falls_back_to_csv_when_engine_lacks_bin_prompt(self):
        e = self._make_engine(bin_prompt=False)
        ids = list(range(8192))
        e._send_prompt("GEN 16", ids)
        raw = e.proc.stdin.getvalue()
        self.assertTrue(raw.startswith(b"GEN 16 0,1,2,3,"))
        self.assertTrue(raw.endswith(b",8191\n"))
        self.assertNotIn(b"@bin:", raw)

    def test_long_prompt_falls_back_to_csv_when_switch_disabled(self):
        e = self._make_engine(bin_prompt=True, env={"STRATA_IPC_BINARY_PROMPT": "0"})
        ids = list(range(8192))
        e._send_prompt("BCO 1", ids)
        raw = e.proc.stdin.getvalue()
        self.assertTrue(raw.startswith(b"BCO 1 0,1,2,3,"))
        self.assertNotIn(b"@bin:", raw)


if __name__ == "__main__":
    unittest.main()
