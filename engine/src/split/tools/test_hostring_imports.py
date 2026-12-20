"""CPU only. Read dumpbin /imports on stdin and optionally /symbols from a file."""
import re
import sys
from pathlib import Path


def check_imports(report, symbols=""):
    # Some CUDA toolchains resolve the runtime through a loader. In that
    # case require both an actual module report and its unresolved calls.
    if not re.search(r"\b(?:cublas\w*|cudart\w*|nvcuda)\.dll\b", report, re.I):
        raise ValueError("missing CUDA module imports")
    calls = report + "\n" + symbols
    if not re.search(r"(?:\b|__imp_)cuda(?:Malloc|Memcpy|Stream|Event)\w*\b", calls):
        raise ValueError("missing CUDA runtime references")
    forbidden = sorted(set(re.findall(r"(?:\b|__imp_)cu\w*(?:Peer|P2P)\w*\b", calls, re.I)))
    if forbidden:
        raise ValueError(f"unexpected device transport references: {forbidden}")


def test_rejects_invalid_reports():
    valid = "cudart64_13.dll cudaMemcpyAsync"
    check_imports(valid)
    check_imports("cublas64_13.dll", "UNDEF | cudaStreamCreate")
    for report, symbols in (("", ""), ("cublas64_13.dll", ""), (valid + " cudaDeviceCanAccessPeer", ""),
                            (valid, "__imp_cuMemcpyPeerAsync"), (valid, "cudaDeviceGetP2PAttribute")):
        try:
            check_imports(report, symbols)
        except ValueError:
            continue
        raise AssertionError(report)


if __name__ == "__main__":
    test_rejects_invalid_reports()
    refs = ""
    if len(sys.argv) > 1:
        with Path(sys.argv[1]).open(encoding="ascii", errors="replace") as stream:
            refs = "".join(line for line in stream if "UNDEF" in line)
    check_imports(sys.stdin.buffer.read().decode("ascii", "replace"), refs)
    print("HostRing imports OK")
