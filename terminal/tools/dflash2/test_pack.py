"""Portable CPU checks for the v0.2.0 draft vocabulary and output head."""

from pathlib import Path

import numpy as np
import pytest
import torch

from tools import dflash2_pack as pack


@pytest.mark.parametrize("size", [96000, 116000, 128000])
def test_bilingual_vocab_contains_the_64k_subset(tmp_path, size):
    source = Path(__file__).resolve().parents[2] / "data" / "draft_vocab.bin"
    small, large = tmp_path / "small.bin", tmp_path / "large.bin"
    pack.build_vocab_64k(source, small)
    assert pack.build_vocab_bilingual(source, large, size) == size
    ids = np.fromfile(large, dtype="<i4")
    assert len(ids) == size and 0 <= ids[0] < ids[-1] < 248320
    assert np.all(np.diff(ids) > 0)
    assert np.isin(np.fromfile(small, dtype="<i4"), ids).all()


def test_bilingual_vocab_rejects_overwrite_and_invalid_sizes(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="overwrite"):
        pack.build_vocab_bilingual(source, source)
    for size in (95999, 128001):
        with pytest.raises(ValueError, match="target_size"):
            pack.build_vocab_bilingual(source, tmp_path / "out.bin", size)
    assert source.read_bytes() == b"original"


def test_pack_rejects_input_as_output(tmp_path):
    source = tmp_path / "input.bin"
    source.write_bytes(b"original")
    alias = tmp_path / "alias.bin"
    alias.hardlink_to(source)
    for output in (source, alias):
        with pytest.raises(ValueError, match="overwrite"):
            pack.pack(source, tmp_path / "config.json", output, q4=True)
        with pytest.raises(ValueError, match="overwrite"):
            pack.convert_selector_q4(source, output)
        with pytest.raises(ValueError, match="overwrite"):
            pack.pack_q4_head_file(source, output)
        assert source.read_bytes() == b"original"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_q4_head_streaming_preserves_vocab_order(tmp_path, dtype):
    save_file = pytest.importorskip("safetensors.torch").save_file
    head = torch.arange(-128, 128, device="cpu").reshape(4, 64).to(dtype)
    source, vocab, dest = (tmp_path / name for name in ("head.safetensors", "ids.bin", "head.q4"))
    save_file({"lm_head.weight": head}, source)
    ids = np.array([3, 0, 2], dtype="<i4")
    ids.tofile(vocab)
    assert pack.pack_q4_head_file(source, dest, vocab_path=vocab, rows_per_step=2) == 3 * 2 * 18
    assert dest.read_bytes() == pack.quant_q4_0(head.float().numpy()[ids])
    np.array([4], dtype="<i4").tofile(vocab)
    with pytest.raises(ValueError, match="out of range"):
        pack.pack_q4_head_file(source, dest, vocab_path=vocab)
