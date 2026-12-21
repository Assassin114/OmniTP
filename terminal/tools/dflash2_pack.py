#!/usr/bin/env python3
"""Pack the incoai DFlash2 drafter for Qwen3.8-Flash-Next (safetensors) into the engine's runtime file.

    python tools/dflash2_pack.py model.safetensors config.json out.pack [--q4_0] [--q4_0-selector] [--q4_0-head HEAD_SAFETENSORS]
    python tools/dflash2_pack.py --convert-selector in.pack out.pack      (a finished Q4_0 pack: its bf16 selector codebooks become Q4_0, nothing else changes)
    python tools/dflash2_pack.py --build-vocab-64k draft_vocab_qwen_64k.bin [--source terminal/data/draft_vocab.bin]
    python tools/dflash2_pack.py --build-vocab-bilingual draft_vocab_qwen_bilingual.bin [--size 116000] [--source terminal/data/draft_vocab.bin]
    python tools/dflash2_pack.py --pack-q4-head head.safetensors out_head.q4_0.bin [--tensor lm_head.weight] [--vocab draft_vocab.bin]

Format (little endian): "DF2P", u32 version (1), u32 index_len, a text index (padded with spaces so the data starts on a 4096 multiple), then
the tensors, each 256-byte aligned at its offset (from the end of the index).  Index lines: "cfg <key> <value>", "t <name> <dtype> <rows>
<cols> <offset> <bytes>" (a matrix [out][in] is rows x cols; a vector or codebook row set is the leading dims folded into rows), "end".
dtypes: "q8_0" (ggml Q8_0 blocks, 34 bytes per 32 values, rows of the weight matrix [out][in] one after the other: what the engine's
multi-column MMVQ reads), "f32" (norms, the two conv base kernels), "q4_0" (--q4_0: ggml Q4_0 blocks, 18 bytes per 32 values, the matrices only; the engine tiles them like Q8_0, see gemm4_kernel in
src/kernels/cuda/dflash2.cu), "bf16" (the selector's two codebooks: only gathered rows are read; with --q4_0-selector they are "q4_0" rows in block order, not tiled).
The matrices' quantization matches ggml's quantize_row_q8_0 (d = amax / 127, q = round(x / d), d stored as fp16); the research harness
(tools/dflash2/q8test.py) measured no acceptance loss from it.
"""
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json
import os
import struct
from pathlib import Path

import numpy as np


class SafeTensors:
    """A .safetensors file read with numpy alone (no torch, no safetensors package: this runs on the person's PC, where neither is
    installed). The format is a little-endian u64 header length, a JSON header {name: {dtype, shape, data_offsets}}, then the raw data."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            if n > (64 << 20):
                raise ValueError("not a safetensors file (header too large)")
            self.header = json.loads(fh.read(n))
        self.base = 8 + n
        self.header.pop("__metadata__", None)

    def raw(self, name):
        """-> (dtype string, shape, uint8 memmap of the tensor's bytes)"""
        info = self.header[name]
        lo, hi = info["data_offsets"]
        return info["dtype"], info["shape"], np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.base + lo, shape=(hi - lo,))

    def get_float32(self, name):
        """-> float32 ndarray (bf16 and f16 tensors are widened exactly)"""
        dtype, shape, data = self.raw(name)
        if dtype == "BF16":
            return (np.frombuffer(data, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F16":
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(data, dtype=np.float32).reshape(shape).copy()
        raise ValueError("%s: unsupported dtype %s" % (name, dtype))

    def get_bf16_bits(self, name):
        dtype, shape, data = self.raw(name)
        if dtype != "BF16":
            raise ValueError("%s: expected BF16, found %s" % (name, dtype))
        return np.frombuffer(data, dtype=np.uint16).reshape(shape).copy()


def load_tensor(f, name):
    """-> float32 ndarray (bf16 tensors are widened exactly)"""
    return f.get_float32(name)


def raw_bf16(f, name):
    return np.ascontiguousarray(f.get_bf16_bits(name))


def quant_q8_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 blocks (fp16 d, 32 int8)"""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    d = amax / 127.0
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
    q = np.rint(b * inv[..., None]).astype(np.int8)       # round half to even; ggml uses roundf (ties are measure-zero for these weights)
    out = np.empty((rows, cols // 32, 34), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quant_q4_0(w):
    """w: float32 [rows, cols], cols % 32 == 0 -> bytes of rows * cols/32 ggml Q4_0 blocks (fp16 d, 16 bytes: value i in the low nibble of byte i, value i + 16 in the high
    nibble).  ggml's quantize_row_q4_0_ref: d = (the value of largest magnitude) / -8, q = min(15, int(x / d + 8.5)); the scale is stored as fp16, q uses the float d."""
    rows, cols = w.shape
    assert cols % 32 == 0
    b = w.reshape(rows, cols // 32, 32).astype(np.float32)
    idx = np.abs(b).argmax(axis=-1)
    mx = np.take_along_axis(b, idx[..., None], axis=-1)[..., 0]
    d = mx / np.float32(-8.0)
    inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0).astype(np.float32)
    q = np.minimum(15, (b * inv[..., None] + np.float32(8.5)).astype(np.int32)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), np.uint8)
    out[..., :2] = d.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return out.tobytes()


def _check_output(output, *sources):
    target = os.path.realpath(output)
    for source in sources:
        if source is None:
            continue
        if target == os.path.realpath(source) or (
            os.path.exists(source) and os.path.exists(target) and os.path.samefile(source, target)
        ):
            raise ValueError(f"refusing to overwrite input file: {source}")


def pack(st_path, cfg_path, out_path, say=print, q4=False, q4_selector=False, q4_head_path=None, q4_head_tensor="lm_head.weight"):
    """Write the engine's runtime file for the drafter in `st_path` (+ its config.json). Returns the number of bytes written."""
    _check_output(out_path, st_path, cfg_path, q4_head_path)
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    dc = cfg["dflash_config"]
    is_causal = bool(dc.get("is_causal", cfg.get("is_causal", False)))
    f = SafeTensors(st_path)
    tensors = []
    blobs = []

    def add(name, dtype, shape, data):
        tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "bytes": len(data)})
        blobs.append(data)

    def mat(name, new=None):
        w = load_tensor(f, name)
        assert w.ndim == 2
        if q4:
            add(new or name, "q4_0", w.shape, quant_q4_0(w))
        else:
            add(new or name, "q8_0", w.shape, quant_q8_0(w))

    def vec(name, new=None):
        w = load_tensor(f, name)
        add(new or name, "f32", w.shape, np.ascontiguousarray(w, np.float32).tobytes())

    L = cfg["num_hidden_layers"]
    mat("fc.weight")
    vec("hidden_norm.weight")
    vec("norm.weight")
    for l in range(L):
        p = "layers.%d." % l
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                  "mlp.down_proj", "attention_conv.kernel_projection", "mlp_conv.kernel_projection"):
            mat(p + n + ".weight")
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            vec(p + n + ".weight")
        vec(p + "attention_conv.base_kernel")
        vec(p + "mlp_conv.base_kernel")
    mat("candidate_selector.hidden_projection.weight")
    for n in ("predecessor_codebook", "successor_codebook"):
        if q4_selector:   # --q4_0-selector: ggml Q4_0 rows in block order (NOT tiled): 8 blocks of 18 bytes a row of 256, the community GGUF's selector_* bytes
            w = load_tensor(f, "candidate_selector." + n)
            add("candidate_selector." + n, "q4_0", w.shape, quant_q4_0(w))
            continue
        a = raw_bf16(f, "candidate_selector." + n)
        add("candidate_selector." + n, "bf16", a.shape, a.tobytes())
    if q4_head_path:
        hf = SafeTensors(q4_head_path)
        hw = load_tensor(hf, q4_head_tensor)
        assert hw.ndim == 2
        add("lm_head.weight", "q4_0", hw.shape, quant_q4_0(hw))

    meta = {
        "hidden": cfg["hidden_size"], "layers": L, "heads": cfg["num_attention_heads"], "kv_heads": cfg["num_key_value_heads"],
        "head_dim": cfg["head_dim"], "inter": cfg["intermediate_size"], "window": cfg["sliding_window"], "rope_theta": cfg["rope_parameters"]["rope_theta"],
        "eps": cfg["rms_norm_eps"], "block": dc["block_size"], "conv_group": dc["conv_group_size"], "conv_kernel": dc["conv_kernel_size"],
        "mask_token": dc["mask_token_id"], "rank": dc["selector_rank"], "top_k": dc["selector_top_k"], "taps": dc["target_layer_ids"],
        "vocab": cfg["vocab_size"], "source": "incoai/Qwen3.8-Flash-Next-DFlash2 a22a1744",
    }
    if is_causal:
        meta["causal"] = 1
    # offsets: relative to the end of the (padded) index; 256-byte aligned
    off = 0
    for t in tensors:
        off = (off + 255) & ~255
        t["offset"] = off
        off += t["bytes"]
    lines = []
    for k, v in meta.items():
        if k == "taps":
            v = ",".join(str(x) for x in v)
        lines.append("cfg %s %s" % (k, str(v).replace(" ", "_")))
    for t in tensors:
        sh = t["shape"] + [1] * (2 - len(t["shape"])) if len(t["shape"]) < 2 else t["shape"]
        lines.append("t %s %s %d %d %d %d" % (t["name"], t["dtype"], int(np.prod(sh[:-1])), sh[-1], t["offset"], t["bytes"]))
    lines.append("end")
    js = ("\n".join(lines) + "\n").encode()
    js += b" " * ((-(len(js) + 12)) % 4096)
    with open(out_path, "wb") as o:
        o.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
        base = o.tell()
        for t, b in zip(tensors, blobs):
            o.seek(base + t["offset"])
            o.write(b)
    say("wrote %s: %d tensors, %.1f MB" % (out_path, len(tensors), (base + off) / 1e6))
    return base + off


def convert_selector_q4(src_path, dst_path, say=print, rows_per_step=16384):
    """Rewrite a finished DF2P pack with the selector's two codebooks as Q4_0 rows: every other tensor's bytes are carried over unchanged, the two bf16 codebooks
    (tensors `candidate_selector.predecessor_codebook` / `successor_codebook`, [vocab x 256]) are widened exactly to float32 and quantized by quant_q4_0, which is
    ggml's quantize_row_q4_0_ref.  The result is byte-identical to `pack(..., q4=True, q4_selector=True)` from the same safetensors file (and the codebooks are the
    bytes of the community GGUF nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF, selector_predecessor / selector_successor).  Memory stays under ~300 MB: the codebooks go
    through `rows_per_step` rows at a time.  Returns the size written.  Needs only numpy, no network."""
    _check_output(dst_path, src_path)
    with open(src_path, "rb") as fh:
        if fh.read(4) != b"DF2P":
            raise ValueError("not a DF2P pack")
        version, index_len = struct.unpack("<II", fh.read(8))
        if version != 1:
            raise ValueError("unknown DF2P version %d" % version)
        index = fh.read(index_len).decode()
        base = 12 + index_len
        cfg_lines, tensors = [], []
        for line in index.split("\n"):
            w = line.split()
            if not w or w[0] == "end":
                continue
            if w[0] == "cfg":
                cfg_lines.append(line)
            elif w[0] == "t":
                tensors.append({"name": w[1], "dtype": w[2], "rows": int(w[3]), "cols": int(w[4]), "offset": int(w[5]), "bytes": int(w[6])})
        books = ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook")
        for t in tensors:
            if t["name"] in books:
                if t["dtype"] != "bf16":
                    raise ValueError("%s is already %s" % (t["name"], t["dtype"]))
                if t["cols"] % 32:
                    raise ValueError("%s: %d columns" % (t["name"], t["cols"]))
        off = 0
        for t in tensors:
            if t["name"] in books:
                t["new_bytes"] = t["rows"] * (t["cols"] // 32) * 18
                t["new_dtype"] = "q4_0"
            else:
                t["new_bytes"], t["new_dtype"] = t["bytes"], t["dtype"]
            off = (off + 255) & ~255
            t["new_offset"] = off
            off += t["new_bytes"]
        lines = list(cfg_lines)
        for t in tensors:
            lines.append("t %s %s %d %d %d %d" % (t["name"], t["new_dtype"], t["rows"], t["cols"], t["new_offset"], t["new_bytes"]))
        lines.append("end")
        js = ("\n".join(lines) + "\n").encode()
        js += b" " * ((-(len(js) + 12)) % 4096)
        with open(dst_path, "wb") as out:
            out.write(b"DF2P" + struct.pack("<II", 1, len(js)) + js)
            new_base = out.tell()
            for t in tensors:
                out.seek(new_base + t["new_offset"])
                fh.seek(base + t["offset"])
                if t["name"] not in books:
                    left = t["bytes"]
                    while left:
                        block = fh.read(min(left, 1 << 24))
                        if not block:
                            raise ValueError("%s: the pack is shorter than its index" % t["name"])
                        out.write(block)
                        left -= len(block)
                    continue
                for r0 in range(0, t["rows"], rows_per_step):
                    n = min(rows_per_step, t["rows"] - r0)
                    raw = np.frombuffer(fh.read(n * t["cols"] * 2), dtype=np.uint16)
                    if raw.size != n * t["cols"]:
                        raise ValueError("%s: the pack is shorter than its index" % t["name"])
                    w = (raw.astype(np.uint32) << 16).view(np.float32).reshape(n, t["cols"])
                    out.write(quant_q4_0(w))
            out.seek(new_base + off)        # the last tensor ends the file (the pack writer's size is base + off too)
            out.truncate(new_base + off)
    say("wrote %s: %d tensors, %.1f MB" % (dst_path, len(tensors), (new_base + off) / 1e6))
    return new_base + off


def build_vocab_64k(source, output):
    """Rebuild the Qwen 248320 bilingual subset from the English + CJK draft_vocab.bin."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("refusing to overwrite the source vocabulary")
    if source.stat().st_size != 106299 * 4:
        raise ValueError("expected 106299 little-endian int32 token IDs")
    ids = np.fromfile(source, dtype="<i4")
    if ids.min() < 0 or ids.max() >= 248320 or np.unique(ids).size != 106299:
        raise ValueError("invalid or duplicate Qwen token IDs")

    # The reference file appends CJK IDs in ascending order to its English/code
    # prefix. These two ID bands reproduce the published Chinese selection for
    # this tokenizer. Keep the English specials, then fill by ascending ID.
    english, cjk = ids[:40525], ids[40525:]
    keep = ((95726 <= cjk) & (cjk <= 107667)) | ((107670 <= cjk) & (cjk <= 110047))
    if not np.all(cjk[1:] > cjk[:-1]) or keep.sum() != 13999:
        raise ValueError("expected the Qwen English + CJK draft vocabulary")
    chosen = np.zeros(248320, dtype=bool)
    chosen[english] = True
    chosen[cjk[keep]] = True
    chosen[np.flatnonzero(~chosen)[:64000 - chosen.sum()]] = True
    output.write_bytes(np.flatnonzero(chosen).astype("<i4").tobytes())


def build_vocab_bilingual(source, output, target_size=116000, vocab_size=248320):
    """Build a 96K..128K English + Code + CJK bilingual union draft vocabulary (superset of the 64K subset).

    Never modifies `source` or any existing repository `data/` binary; writes sorted unique little-endian int32 IDs to `output`."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("refusing to overwrite the source vocabulary")
    if target_size < 96000 or target_size > 128000 or target_size > vocab_size:
        raise ValueError("target_size must be in 96000..128000 and <= vocab_size")
    if source.stat().st_size != 106299 * 4:
        raise ValueError("expected 106299 little-endian int32 token IDs")
    ids = np.fromfile(source, dtype="<i4")
    if ids.min() < 0 or ids.max() >= vocab_size or np.unique(ids).size != 106299:
        raise ValueError("invalid or duplicate Qwen token IDs")

    english, cjk = ids[:40525], ids[40525:]
    keep_core = ((95726 <= cjk) & (cjk <= 107667)) | ((107670 <= cjk) & (cjk <= 110047))
    if not np.all(cjk[1:] > cjk[:-1]) or keep_core.sum() != 13999:
        raise ValueError("expected the Qwen English + CJK draft vocabulary")

    # 1. Start from the exact 64K bilingual subset so 96K..128K is a strict superset of 64K.
    chosen = np.zeros(vocab_size, dtype=bool)
    chosen[english] = True
    chosen[cjk[keep_core]] = True
    chosen[np.flatnonzero(~chosen)[:64000 - int(chosen.sum())]] = True

    # 2. Union remaining CJK / multilingual IDs from the 106299 reference table in ascending ID order.
    extra_cjk = cjk[~chosen[cjk]]
    need = target_size - int(chosen.sum())
    if need > 0 and extra_cjk.size > 0:
        chosen[extra_cjk[:need]] = True

    # 3. For sizes > union(64K, 106299), top up by lowest BPE merge rank (ascending token ID).
    need = target_size - int(chosen.sum())
    if need > 0:
        chosen[np.flatnonzero(~chosen)[:need]] = True

    out_ids = np.flatnonzero(chosen).astype("<i4")
    if out_ids.size != target_size:
        raise ValueError("internal error: generated %d IDs instead of %d" % (out_ids.size, target_size))
    output.write_bytes(out_ids.tobytes())
    return int(out_ids.size)


def pack_q4_head_file(st_path, out_path, tensor_name="lm_head.weight", vocab_path=None, say=print, rows_per_step=16384):
    """Quantize a full or subset LM head tensor from safetensors into ggml Q4_0 blocks (18 bytes / 32 values), streaming in chunks."""
    _check_output(out_path, st_path, vocab_path)
    f = SafeTensors(st_path)
    dtype, shape, data = f.raw(tensor_name)
    if len(shape) != 2:
        raise ValueError("%s: expected 2D matrix, got shape %r" % (tensor_name, shape))
    rows, cols = int(shape[0]), int(shape[1])
    if cols % 32 != 0:
        raise ValueError("%s: cols=%d must be divisible by 32" % (tensor_name, cols))
    row_idx = None
    if vocab_path is not None:
        row_idx = np.fromfile(vocab_path, dtype="<i4")
        if row_idx.size == 0 or row_idx.min() < 0 or row_idx.max() >= rows:
            raise ValueError("vocab IDs out of range for %d head rows" % rows)
    elem_bytes = 2 if dtype in ("BF16", "F16") else (4 if dtype == "F32" else 0)
    if elem_bytes == 0:
        raise ValueError("%s: unsupported dtype %s" % (tensor_name, dtype))

    def decode_rows(indices):
        raw = np.empty((len(indices), cols * elem_bytes), dtype=np.uint8)
        row_stride = cols * elem_bytes
        for k, r in enumerate(indices):
            off = int(r) * row_stride
            raw[k] = data[off:off + row_stride]
        if dtype == "BF16":
            return (np.frombuffer(raw.tobytes(), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(len(indices), cols)
        if dtype == "F16":
            return np.frombuffer(raw.tobytes(), dtype=np.float16).astype(np.float32).reshape(len(indices), cols)
        return np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(len(indices), cols)

    total_rows = int(row_idx.size) if row_idx is not None else rows
    written = 0
    with open(out_path, "wb") as out:
        for r0 in range(0, total_rows, rows_per_step):
            n = min(rows_per_step, total_rows - r0)
            if row_idx is not None:
                w = decode_rows(row_idx[r0:r0 + n])
            else:
                off0 = r0 * cols * elem_bytes
                chunk = data[off0:off0 + n * cols * elem_bytes]
                if dtype == "BF16":
                    w = (np.frombuffer(chunk, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, cols)
                elif dtype == "F16":
                    w = np.frombuffer(chunk, dtype=np.float16).astype(np.float32).reshape(n, cols)
                else:
                    w = np.frombuffer(chunk, dtype=np.float32).reshape(n, cols)
            blob = quant_q4_0(w)
            out.write(blob)
            written += len(blob)
    say("wrote %s: %d x %d Q4_0 head, %.1f MB" % (out_path, total_rows, cols, written / 1e6))
    return written


def main():
    if sys.argv[1:2] == ["--build-vocab-64k"]:
        import argparse
        parser = argparse.ArgumentParser(prog=f"{sys.argv[0]} --build-vocab-64k", description=build_vocab_64k.__doc__)
        parser.add_argument("output", nargs="?", default="draft_vocab_qwen_64k.bin")
        parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "data/draft_vocab.bin",
                            help="original 106299-row English + CJK vocabulary")
        args = parser.parse_args(sys.argv[2:])
        try:
            build_vocab_64k(args.source, args.output)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(f"Wrote 64000 Qwen token IDs to {args.output}")
        return
    if sys.argv[1:2] == ["--build-vocab-bilingual"]:
        import argparse
        parser = argparse.ArgumentParser(prog=f"{sys.argv[0]} --build-vocab-bilingual", description=build_vocab_bilingual.__doc__)
        parser.add_argument("output", nargs="?", default="draft_vocab_qwen_bilingual.bin")
        parser.add_argument("--size", type=int, default=116000, help="target vocabulary size in 96000..128000 (default 116000)")
        parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "data/draft_vocab.bin",
                            help="original 106299-row English + CJK vocabulary")
        args = parser.parse_args(sys.argv[2:])
        try:
            n = build_vocab_bilingual(args.source, args.output, target_size=args.size)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(f"Wrote {n} Qwen bilingual union token IDs to {args.output}")
        return
    if sys.argv[1:2] == ["--pack-q4-head"]:
        import argparse
        parser = argparse.ArgumentParser(prog=f"{sys.argv[0]} --pack-q4-head", description=pack_q4_head_file.__doc__)
        parser.add_argument("safetensors", help="target model safetensors containing lm_head.weight")
        parser.add_argument("output", help="output raw Q4_0 head file")
        parser.add_argument("--tensor", default="lm_head.weight", help="tensor name in safetensors")
        parser.add_argument("--vocab", type=Path, default=None, help="optional little-endian int32 vocab subset file")
        args = parser.parse_args(sys.argv[2:])
        try:
            pack_q4_head_file(args.safetensors, args.output, tensor_name=args.tensor, vocab_path=args.vocab)
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
        return
    if len(sys.argv) == 4 and sys.argv[1] == "--convert-selector":
        convert_selector_q4(sys.argv[2], sys.argv[3])
        return
    q4_head_path = None
    q4_head_tensor = "lm_head.weight"
    pos = []
    q4_flag = False
    q4_sel_flag = False
    i = 1
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == "--q4_0":
            q4_flag = True
        elif a == "--q4_0-selector":
            q4_sel_flag = True
        elif a == "--q4_0-head" and i + 1 < len(sys.argv):
            q4_head_path = sys.argv[i + 1]
            i += 1
        elif a == "--q4_0-head-tensor" and i + 1 < len(sys.argv):
            q4_head_tensor = sys.argv[i + 1]
            i += 1
        else:
            pos.append(a)
        i += 1
    if len(pos) < 3:
        sys.exit(__doc__)
    pack(*pos[:3], q4=q4_flag or q4_sel_flag, q4_selector=q4_sel_flag, q4_head_path=q4_head_path, q4_head_tensor=q4_head_tensor)


if __name__ == "__main__":
    main()
