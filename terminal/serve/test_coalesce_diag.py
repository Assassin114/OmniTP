"""CPU-only checks for the coalesced prompt diagnostics."""
import contextlib
import io
import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch


class CoalesceDiag(unittest.TestCase):
    def test_defaults_and_override(self):
        with patch.dict(os.environ, {}, clear=True):
            base = runpy.run_path(str(Path(__file__).parent / "server_parts" / "base.py"))
            resolve = base["resolve_batch_defaults"]
            log = io.StringIO()
            with contextlib.redirect_stderr(log):
                self.assertEqual(base["COALESCE_PREFILL"], 0)
                baseline = resolve(4)
                self.assertEqual(baseline["coalesce_prefill"], 0)
                self.assertEqual(log.getvalue(), "")
                self.assertEqual(resolve(4, {"STRATA_COALESCE_DIAG": "1"}), baseline)
                self.assertIn("eligible=0", log.getvalue())
                config = {"STRATA_COALESCE_PREFILL": "4", "STRATA_COALESCE_DIAG": "1"}
                self.assertEqual(resolve(4, config)["coalesce_prefill"], 4)
                self.assertIn("eligible=1", log.getvalue())
                os.environ.update(config)
                before = log.getvalue()
                resolve(4, {"STRATA_COALESCE_DIAG": "0"})
                self.assertEqual(log.getvalue(), before)
