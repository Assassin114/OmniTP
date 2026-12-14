"""CPU-only regression tests for dflash2_pack.py --build-vocab-64k."""
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dflash2_pack as pack  # noqa: E402

SOURCE = HERE.parent / "data/draft_vocab.bin"
REFERENCE = HERE.parents[1] / "engine/src/split/data/draft_vocab_qwen_64k.bin"


class DraftVocab64k(unittest.TestCase):
    def test_cli_matches_shipped_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / REFERENCE.name
            subprocess.run([sys.executable, pack.__file__, "--build-vocab-64k", str(out)], cwd=tmp, check=True)
            raw = out.read_bytes()
            ids = struct.unpack("<64000i", raw)
            self.assertEqual(len(set(ids)), 64000)
            self.assertTrue(all(0 <= i < 248320 for i in ids))
            self.assertEqual(raw, REFERENCE.read_bytes())

    def test_bad_inputs_preserve_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
            raw = SOURCE.read_bytes()
            out.write_bytes(b"previous")
            for invalid in (raw[:-1], raw[4:8] + raw[4:], struct.pack("<i", 248320) + raw[4:]):
                src.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    pack.build_vocab_64k(src, out)
                self.assertEqual(out.read_bytes(), b"previous")
            src.write_bytes(raw)
            with self.assertRaises(ValueError):
                pack.build_vocab_64k(src, src)
            self.assertEqual(src.read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()
