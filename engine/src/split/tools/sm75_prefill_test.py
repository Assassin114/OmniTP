"""CPU layout checks and compile-only SM75 gates. Requires nvcc + host compiler on PATH.

Run python sm75_prefill_test.py in a developer shell. No device or model needed.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile

SPLIT = Path(__file__).resolve().parents[1]
TYPES = {2, 7, 8, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 42}
UNPACK = {12, 18, 42}


def check_layout():
    # HMMA.1688: each valid output has one owner per K partition.
    for n in range(1, 65):
        for compact in (False, True):
            tt = 1 if compact and n <= 16 else 2
            split = (n + 15) // 16 <= tt
            assert split == (n <= 32)
            slots = set()
            for warp in range(4):
                rg, tg = warp % 2, warp // 2
                for lane in range(32):
                    for r in range(2):
                        for u in range(2 * tt):
                            for j in range(4):
                                row = rg * 32 + 16 * r + lane // 4 + (j // 2) * 8
                                col = tg * 16 * tt + 8 * u + 2 * (lane % 4) + j % 2
                                slots.add((col, row))
            assert slots == {(c, r) for c in range(32 * tt) for r in range(64)}
            assert n <= (16 if split else 32) * tt

    # Check each byte of the parallel Q4_K expansion, including cross-byte shifts.
    for a in range(256):
        y = a * 0x01010101
        z = 0xffffffff ^ y
        for b in range(256):
            w = b * 0x01010101
            scales = (w & 0x0f0f0f0f) | ((y >> 2) & 0x30303030)
            mins = ((w >> 4) & 0x0f0f0f0f) | ((z >> 2) & 0x30303030)
            assert scales == ((b & 15) | ((a >> 6) << 4)) * 0x01010101
            assert mins == ((b >> 4) | (((255 - a) >> 6) << 4)) * 0x01010101


def compile_unit(tmp, unit, qwen):
    cuda = os.getenv("CUDA_PATH")
    nvcc = str(Path(cuda) / "bin" / "nvcc") if cuda else "nvcc"
    cmd = [nvcc, "-c", "-arch=sm_75", "--ptxas-options=-v", "-std=c++17",
           "--use_fast_math", "--expt-relaxed-constexpr", "-Wno-deprecated-gpu-targets",
           "-DFNX_NCARD=2", "-DFNX_ARCH=75", "-DFNX_27B=0", "-DFNX_HOSTRING=1",
           "-DFNX_PF_JOB=64", "-DFNX_KPART=5", f"-DFNX_Q4_35B={qwen}",
           "-I", str(SPLIT / "src"), "-I", str(SPLIT / "tools"),
           "-I", str(SPLIT.parents[1] / "include"), str(SPLIT / "src" / (unit + ".cu"))]
    if os.name == "nt":
        cmd.append("-Xcompiler=/utf-8")
    result = subprocess.run(cmd, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    if result.returncode:
        raise RuntimeError(result.stdout)
    return result.stdout


def check_resources(log, qwen):
    expected = {(t, h, u) for t in TYPES for h in range(2 - qwen)
                for u in range(1 + int(not qwen and t in UNPACK))}
    seen = set()
    attention = 0
    for block in log.split("Function properties for ")[1:]:
        name = block.splitlines()[0]
        if "9k_moe_mma" in name:
            match = re.search(r"9k_moe_mmaILi(\d+)ELi64E(?:Lb([01])ELb([01])E)?EE", name)
            assert match and bool(match[2]) == (not qwen), name
            key = tuple(map(int, match.groups("0")))
            assert key not in seen, name
            seen.add(key)
        elif "9k_pf_attnE" in name:
            key = "attention"
            attention += 1
            assert name.endswith("Pfb" if not qwen else "Pf"), name
        else:
            continue
        stats = "\n".join(block.splitlines()[1:3])
        assert stats.splitlines()[0].strip() == (
            "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
        ), (name, stats)
        regs = int(re.search(r"Used (\d+) registers", stats)[1])
        smem = re.search(r"(\d+) bytes smem", stats)
        static = int(smem[1]) if smem else 0
        if key == "attention":
            assert regs <= 128 and static == 0, stats
        else:
            assert static <= 1024, stats
        print(f"Q4_35B={qwen} {key} registers={regs} static_smem={static} stack/spills=0")
    assert seen == expected and attention == 1, (seen ^ expected, attention)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    check_layout()
    with tempfile.TemporaryDirectory() as tmp:
        for qwen in (0, 1):
            check_resources("\n".join(compile_unit(tmp, u, qwen) for u in ("moe_mma", "kernels")), qwen)
