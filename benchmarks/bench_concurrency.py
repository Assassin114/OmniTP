#!/usr/bin/env python3
"""OmniTP Qwen4-35B-A3B multi-slot concurrency benchmark harness (--batch 1..16).

Usage (single run):
  python benchmarks/bench_concurrency.py single \
      --exe ../OmniTP-build/omnitp.exe \
      --model ./models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
      --mtp ./models/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
      --profile ./results/qwen4_35b_expert_routes.bin \
      --batch 4 --prompt-len 1024 --max-new 256 --max-context 65536

On Linux use --exe ../OmniTP-build/omnitp.
Set --env OMNITP_TRANSPORT=nvlink or hostring to select a specific transport.

Usage (suite):
  python benchmarks/bench_concurrency.py suite \
      --build-root ../OmniTP-build --arch 75 --cards 2 \
      --model ... --mtp ... --profile ... \
      --out ./results/qwen4_35b_q8_concurrency.json --group A
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE_SUFFIX = ".exe" if os.name == "nt" else ""
TOOLS_DIR = REPO_ROOT / "terminal" / "tools"
sys.path.insert(0, str(TOOLS_DIR))
import strata_tokenizer as ST  # noqa: E402


SLOT_TOPICS = [
    ("Distributed consensus", "Explain Raft leader election, log replication, term numbers, and split-vote recovery with concrete cluster examples."),
    ("Database indexing", "Compare B+ trees and LSM-trees across write amplification, read latency, compaction stalls, and range scan tradeoffs."),
    ("Compiler optimization", "Detail static single assignment form, dominator trees, loop-invariant code motion, and linear scan register allocation."),
    ("GPU architecture", "Analyze tensor core warp matrix instructions, shared memory bank conflicts, L2 cache residency, and warp occupancy."),
    ("Network transport", "Contrast QUIC over UDP against HTTP/2 over TCP regarding head-of-line blocking, 0-RTT handshakes, and loss recovery."),
    ("Cryptography design", "Walk through authenticated encryption with AES-GCM, nonce reuse catastrophic failures, and ChaCha20-Poly1305 trade-offs."),
    ("Operating systems", "Describe copy-on-write page faults, TLB shootdowns across cores, huge page fragmentation, and NUMA balancing."),
    ("Numerical linear algebra", "Explain tiled GEMM blocking, Kahan compensated summation, Householder QR reflections, and condition number bounds."),
]


def build_prompt_ids(tok: Any, slot_idx: int, target_len: int, phase: str, *, thinking: bool = False) -> list[int]:
    """Build distinct, non-overlapping prompt token IDs of exact `target_len`."""
    title, question = SLOT_TOPICS[slot_idx % len(SLOT_TOPICS)]
    prefix = f"<|im_start|>system\nPhase={phase} Channel={slot_idx} Topic={title}<|im_end|>\n<|im_start|>user\n"
    suffix = f"\n\nCore Question ({phase}-{slot_idx}): {question} Please answer thoroughly without omitting edge cases.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if thinking:
        suffix = suffix.removesuffix("\n</think>\n\n")
    base_unit = (
        f"[Record {phase}-{slot_idx:02d}] Domain={title}. Case study analyzing workload scaling under constrained bandwidth, "
        f"state synchronization across worker nodes, memory hierarchy pressure, and latency tail percentiles. "
    )

    pre_ids = tok.encode(prefix, parse_special=True)
    suf_ids = tok.encode(suffix, parse_special=True)
    unit_ids = tok.encode(base_unit, parse_special=True)
    if len(pre_ids) + len(suf_ids) >= target_len:
        combined = pre_ids + suf_ids
        return combined[-target_len:]

    need_body = target_len - len(pre_ids) - len(suf_ids)
    body_ids: list[int] = []
    rep = 0
    while len(body_ids) < need_body:
        tag_ids = tok.encode(f"Section {phase}-{slot_idx}-{rep}: ", parse_special=True)
        body_ids.extend(tag_ids)
        body_ids.extend(unit_ids)
        rep += 1
    body_ids = body_ids[:need_body]
    return pre_ids + body_ids + suf_ids


def kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Force-terminate process and any child processes cleanly on timeout/error."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def drain_stderr(pipe: Any, lines: list[str], log_path: pathlib.Path | None) -> None:
    """Continuously collect engine stderr into memory and optional log file."""
    f = open(log_path, "w", encoding="utf-8", errors="replace") if log_path else None
    try:
        for line in pipe:
            s = line.rstrip("\r\n")
            lines.append(s)
            if f is not None:
                f.write(s + "\n")
                f.flush()
    except Exception:
        pass
    finally:
        if f is not None:
            f.close()


def send_cmd(proc: subprocess.Popen[str], line: str) -> None:
    """Write one protocol command to engine stdin and flush."""
    assert proc.stdin is not None
    proc.stdin.write(line + "\n")
    proc.stdin.flush()


def parse_stderr_metrics(stderr_lines: list[str]) -> dict[str, Any]:
    """Extract KV pool capacity, per-card free VRAM, pauses, and batch stats."""
    info: dict[str, Any] = {
        "kv_positions": None,
        "vram_free_mib": None,
        "kv_pauses": 0,
        "kv_resumes": 0,
        "prefill_config": [],
        "expert_vram_info": [],
        "batch_stats_lines": [],
    }
    kv_re = re.compile(r"K/V pool \(int8\)\s+(\d+)\s+positions free;\s+VRAM free\s+(\d+)\s*/\s*(\d+)\s+MiB")
    for s in stderr_lines:
        m = kv_re.search(s)
        if m:
            info["kv_positions"] = int(m.group(1))
            info["vram_free_mib"] = [int(m.group(2)), int(m.group(3))]
        if s.startswith(("fnx: Qwen4 prompt budget:", "fnx: prompt path:")):
            info["prefill_config"].append(s)
        if "K/V pool full" in s or "paused" in s:
            info["kv_pauses"] += 1
        if "resumed:" in s:
            info["kv_resumes"] += 1
        if "arena" in s.lower() or "experts in" in s.lower():
            info["expert_vram_info"].append(s)
        if "batch:" in s or "windows" in s:
            info["batch_stats_lines"].append(s)
    return info


def run_wave(
    proc: subprocess.Popen[str],
    batch: int,
    prompts: list[list[int]],
    max_new: int,
    label: str,
    sampling: str = 'temperature=0',
    *,
    capture_slot0: list[int] | None = None,
) -> dict[str, Any]:
    """Execute either --batch 1 (GEN) or --batch N (BGEN) wave and gather metrics."""
    assert proc.stdout is not None
    out = proc.stdout
    if batch == 1:
        ids_str = ",".join(map(str, prompts[0]))
        t0 = time.perf_counter()
        send_cmd(proc, f"GEN {max_new} {sampling} {ids_str}")
        got: list[int] = []
        done_fields: list[str] | None = None
        for raw in out:
            s = raw.strip()
            if not s:
                continue
            if s.startswith("T "):
                got.append(int(s.split()[1]))
            elif s.startswith("DONE "):
                done_fields = s.split()
                break
            elif s.startswith("ERR"):
                raise RuntimeError(f"{label} engine error: {s}")
        t1 = time.perf_counter()
        if done_fields is None:
            raise RuntimeError(f"{label} EOF before DONE")
        gen = int(done_fields[1])
        if len(got) != gen or gen != max_new:
            raise RuntimeError(f"{label} produced {len(got)} tokens, expected {max_new}")
        ptoks = int(done_fields[2])
        p_ms = float(done_fields[3])
        d_ms = float(done_fields[4])
        finish = done_fields[5]
        acc = int(done_fields[6])
        off = int(done_fields[7])
        reused = int(done_fields[8]) if len(done_fields) > 8 else 0
        decode_tok_s = (gen / (d_ms / 1000.0)) if d_ms > 0 else 0.0
        prompt_tok_s = (ptoks / (p_ms / 1000.0)) if p_ms > 0 else 0.0
        e2e_tok_s = gen / max(t1 - t0, 1e-9)
        if capture_slot0 is not None:
            capture_slot0.extend(got)
        digest = hashlib.sha256(",".join(map(str, got)).encode("utf-8")).hexdigest()[:16]
        return {
            "batch": 1,
            "prompt_tokens": ptoks,
            "reused_tokens": reused,
            "generated_tokens": gen,
            "prompt_ms": round(p_ms, 2),
            "decode_ms": round(d_ms, 2),
            "wall_s": round(t1 - t0, 3),
            "prompt_tok_s": round(prompt_tok_s, 2),
            "steady_agg_tok_s": round(decode_tok_s, 2),
            "post_admit_agg_tok_s": round(decode_tok_s, 2),
            "e2e_agg_tok_s": round(e2e_tok_s, 2),
            "per_slot_tok_s": round(decode_tok_s, 2),
            "drafts_accepted": acc,
            "drafts_offered": off,
            "accept_rate": round(acc / off, 4) if off > 0 else 0.0,
            "finish": finish,
            "slot0_sha16": digest,
            "slot0_head": got[:16],
            **({"slot_token_ids": [got]} if os.getenv("FNX_BENCH_TOKEN_IDS") == "1" else {}),
        }

    # Multi-slot batch >= 2
    got_map: dict[int, list[int]] = {i: [] for i in range(batch)}
    bdone_info: dict[int, dict[str, Any]] = {}
    total_tokens = 0
    t_admit_start = time.perf_counter()
    t_first_bdone: float | None = None
    tokens_at_first_bdone = 0
    t_all_admitted: float | None = None
    tokens_at_admitted = 0

    for i in range(batch):
        ids_str = ",".join(map(str, prompts[i]))
        send_cmd(proc, f"BGEN {i} {max_new} {sampling} {ids_str}")
        for raw in out:
            s = raw.strip()
            if not s:
                continue
            if s.startswith("T "):
                got_map[i].append(int(s.split()[1]))
                total_tokens += 1
            elif s.startswith("BT "):
                _, sl_s, tok_s = s.split()
                got_map[int(sl_s)].append(int(tok_s))
                total_tokens += 1
            elif s.startswith("BDONE "):
                parts = s.split()
                sl = int(parts[1])
                bdone_info[sl] = {
                    "produced": int(parts[2]),
                    "finish": parts[3],
                    "ms": float(parts[4]),
                    "acc": int(parts[5]),
                    "off": int(parts[6]),
                    "rounds": int(parts[7]),
                }
                if t_first_bdone is None:
                    t_first_bdone = time.perf_counter()
                    tokens_at_first_bdone = total_tokens
            elif s.startswith("ERR"):
                raise RuntimeError(f"{label} engine error during admit slot {i}: {s}")
            elif s.startswith("BADM "):
                parts = s.split()
                admitted_ok = int(parts[2])
                if admitted_ok == 0:
                    raise RuntimeError(f"{label} slot {i} refused admission: {s}")
                if i == batch - 1:
                    t_all_admitted = time.perf_counter()
                    tokens_at_admitted = total_tokens
                break

    if t_all_admitted is None:
        t_all_admitted = time.perf_counter()
        tokens_at_admitted = total_tokens

    while len(bdone_info) < batch:
        raw = out.readline()
        if not raw:
            raise RuntimeError(f"{label} unexpected EOF waiting for BDONE ({len(bdone_info)}/{batch})")
        s = raw.strip()
        if not s:
            continue
        if s.startswith("BT "):
            _, sl_s, tok_s = s.split()
            got_map[int(sl_s)].append(int(tok_s))
            total_tokens += 1
        elif s.startswith("BDONE "):
            parts = s.split()
            sl = int(parts[1])
            bdone_info[sl] = {
                "produced": int(parts[2]),
                "finish": parts[3],
                "ms": float(parts[4]),
                "acc": int(parts[5]),
                "off": int(parts[6]),
                "rounds": int(parts[7]),
            }
            if t_first_bdone is None:
                t_first_bdone = time.perf_counter()
                tokens_at_first_bdone = total_tokens
        elif s.startswith("ERR"):
            raise RuntimeError(f"{label} engine error during decode: {s}")

    t_all_done = time.perf_counter()
    if t_first_bdone is None:
        t_first_bdone = t_all_done
        tokens_at_first_bdone = total_tokens

    for slot, tokens in got_map.items():
        if len(tokens) != bdone_info[slot]["produced"] or len(tokens) != max_new:
            raise RuntimeError(f"{label} slot {slot} emitted {len(tokens)} tokens, expected {max_new}")

    post_dt = max(t_all_done - t_all_admitted, 1e-9)
    post_agg = (total_tokens - tokens_at_admitted) / post_dt

    if t_first_bdone > t_all_admitted + 0.05:
        steady_agg = (tokens_at_first_bdone - tokens_at_admitted) / (t_first_bdone - t_all_admitted)
        steady_source = "full_overlap_window"
    else:
        steady_agg = post_agg
        steady_source = "post_admit_fallback"

    e2e_agg = total_tokens / max(t_all_done - t_admit_start, 1e-9)
    total_acc = sum(v["acc"] for v in bdone_info.values())
    total_off = sum(v["off"] for v in bdone_info.values())
    total_rounds = sum(v["rounds"] for v in bdone_info.values())
    avg_round_ms = (
        sum(v["ms"] / v["rounds"] for v in bdone_info.values() if v["rounds"] > 0) / max(1, len(bdone_info))
    )
    if capture_slot0 is not None:
        capture_slot0.extend(got_map[0])
    digest0 = hashlib.sha256(",".join(map(str, got_map[0])).encode("utf-8")).hexdigest()[:16]

    return {
        "batch": batch,
        "prompt_tokens_each": len(prompts[0]),
        "generated_total": total_tokens,
        "admit_wall_s": round(t_all_admitted - t_admit_start, 3),
        "decode_tail_wall_s": round(post_dt, 3),
        "full_overlap_wall_s": round(max(0.0, t_first_bdone - t_all_admitted), 3),
        "total_wall_s": round(t_all_done - t_admit_start, 3),
        "tokens_at_admitted": tokens_at_admitted,
        "tokens_at_first_bdone": tokens_at_first_bdone,
        "steady_source": steady_source,
        "steady_agg_tok_s": round(steady_agg, 2),
        "post_admit_agg_tok_s": round(post_agg, 2),
        "e2e_agg_tok_s": round(e2e_agg, 2),
        "per_slot_tok_s": round(steady_agg / batch, 2),
        "drafts_accepted": total_acc,
        "drafts_offered": total_off,
        "accept_rate": round(total_acc / total_off, 4) if total_off > 0 else 0.0,
        "total_rounds": total_rounds,
        "avg_slot_round_ms": round(avg_round_ms, 2),
        "slot0_sha16": digest0,
        "slot0_head": got_map[0][:16],
        **({"slot_token_ids": [got_map[i] for i in range(batch)]} if os.getenv("FNX_BENCH_TOKEN_IDS") == "1" else {}),
        "slots": {str(k): bdone_info[k] for k in sorted(bdone_info)},
    }


def run_case(
    tok: Any,
    exe: str,
    model: str,
    mtp: str | None,
    profile: str | None,
    batch: int,
    prompt_len: int,
    max_new: int,
    max_context: int,
    extra_env: dict[str, str],
    log_dir: pathlib.Path | None,
    case_name: str,
    timeout_s: int,
    *,
    sampling: str = "temperature=0",
    thinking: bool = False,
    extra_args: list[str] | None = None,
    measure: Callable[..., dict[str, Any]] = run_wave,
    engine_defaults: bool = False,
) -> dict[str, Any]:
    """Launch one clean sfnx server instance, warm up, measure, and terminate."""
    warmup_prompts = [build_prompt_ids(tok, i, 128, "WARM") for i in range(batch)]
    meas_prompts = [build_prompt_ids(tok, i, prompt_len, f"MEAS-p{prompt_len}", thinking=thinking) for i in range(batch)]

    cmd = [
        exe, "--serve",
        "--native", model,
        "--kv", "int8",
        "--max-context", str(max_context),
        "--ignore-eos",
        "--spec", "4",
        "--lookup", "0",
        "--batch", str(batch),
    ]
    if mtp:
        cmd.extend(["--mtp", mtp])

    if extra_args:
        cmd.extend(extra_args)

    env = dict(os.environ)
    cuda_dirs: list[str] = []
    cuda_candidates = [
        env.get("CUDA_PATH", ""),
    ]
    if os.name == "nt" and env.get("ProgramFiles"):
        tk_root = pathlib.Path(env["ProgramFiles"], "NVIDIA GPU Computing Toolkit", "CUDA")
        if tk_root.is_dir():
            cuda_candidates.extend(str(p) for p in sorted(tk_root.iterdir(), reverse=True) if p.is_dir())
    for croot in cuda_candidates:
        if not croot:
            continue
        for sub in (r"bin\x64", "bin"):
            d = os.path.join(croot, sub)
            if os.path.isdir(d) and d not in cuda_dirs:
                cuda_dirs.append(d)
    if cuda_dirs:
        env["PATH"] = os.pathsep.join(cuda_dirs + [env.get("PATH", "")])

    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if engine_defaults:
        env = {key: value for key, value in env.items() if not key.startswith("FNX_")}
    else:
        env["FNX_ARENA"] = "1"
        env.setdefault("FNX_ARENA_RESERVE_MIB", "2048")
        env["FNX_EXPERT_RAM_GIB"] = "0"
    if profile and os.path.exists(profile):
        env["FNX_EXPERT_PROFILE"] = profile
    env.update(extra_env)

    log_path = (log_dir / f"{case_name}.stderr.log") if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    stderr_lines: list[str] = []
    t_boot = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None and proc.stderr is not None
    err_thread = threading.Thread(target=drain_stderr, args=(proc.stderr, stderr_lines, log_path), daemon=True)
    err_thread.start()

    timed_out = False

    def watchdog() -> None:
        nonlocal timed_out
        timed_out = True
        kill_process_tree(proc)

    timer = threading.Timer(timeout_s, watchdog)
    timer.start()
    try:
        ready_line = ""
        for raw in proc.stdout:
            s = raw.strip()
            if s.startswith("READY "):
                ready_line = s
                break
            if s.startswith("ERR"):
                raise RuntimeError(f"{case_name} failed before READY: {s}")
        if not ready_line:
            rc = proc.wait(timeout=5) if proc.poll() is not None else proc.poll()
            tail = " | ".join(stderr_lines[-10:])
            rc_hex = f"0x{rc & 0xFFFFFFFF:08X}" if rc is not None else "None"
            raise RuntimeError(f"{case_name} exited before READY (rc={rc}/{rc_hex}, timeout={timed_out}): {tail}")
        ready_s = time.perf_counter() - t_boot

        _ = run_wave(proc, batch, warmup_prompts, 16, f"{case_name}/warmup")
        stderr_before_measure = len(stderr_lines)
        meas = measure(proc, batch, meas_prompts, max_new, f"{case_name}/measure", sampling)

        try:
            send_cmd(proc, "QUIT")
            proc.wait(timeout=15)
        except Exception:
            kill_process_tree(proc)
        err_thread.join(timeout=3)

        sys_metrics = parse_stderr_metrics(stderr_lines)
        sys_metrics["batch_reused_tokens"] = sum(
            int(m[1]) for line in stderr_lines[stderr_before_measure:]
            if (m := re.search(r"admitted: prompt \d+ = (\d+) reused", line))
        )
        return {
            "case": case_name,
            "status": "ok",
            "exe": exe,
            "max_context": max_context,
            "prompt_len": prompt_len,
            "max_new": max_new,
            "batch": batch,
            "env": extra_env,
            "ready_s": round(ready_s, 2),
            "ready_line": ready_line,
            **sys_metrics,
            **meas,
        }
    except Exception as ex:
        kill_process_tree(proc)
        err_thread.join(timeout=2)
        return {
            "case": case_name,
            "status": "error",
            "error": str(ex),
            "timed_out": timed_out,
            "batch": batch,
            "prompt_len": prompt_len,
            "max_context": max_context,
            "env": extra_env,
            "stderr_tail": stderr_lines[-20:],
        }
    finally:
        timer.cancel()
        kill_process_tree(proc)


def save_json(path: pathlib.Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def build_suite_cases(build_root: pathlib.Path, arch: str, cards: int, group: str) -> list[dict[str, Any]]:
    """Build deterministic A/B/C concurrency sweep cases."""
    launcher = build_root / f"omnitp{EXE_SUFFIX}"

    def find_exe(transport: str) -> str:
        if launcher.is_file():
            return str(launcher)
        bundled = build_root / "engines" / f"omnitp-q4_35b-sm{arch}-tp{cards}-{transport}{EXE_SUFFIX}"
        if bundled.is_file():
            return str(bundled)
        directory = build_root / f"q4_35b-sm{arch}-{transport}" / "split"
        exe = directory / f"omnitp-tp{cards}{EXE_SUFFIX}"
        if not exe.is_file():
            legacy = directory / f"strata-split-{cards}{EXE_SUFFIX}"
            if legacy.is_file():
                return str(legacy)
        return str(exe)

    nv_exe = find_exe("nvlink")
    hr_exe = find_exe("hostring")
    cases: list[dict[str, Any]] = []

    if group in ("A", "all"):
        for transport, exe in (("nvlink", nv_exe), ("hostring", hr_exe)):
            for b in (1, 2, 4, 8):
                cases.append({
                    "name": f"A_{transport}_p1024_b{b}",
                    "group": "A",
                    "transport": transport,
                    "exe": exe,
                    "batch": b,
                    "prompt_len": 1024,
                    "max_new": 256,
                    "max_context": 65536,
                    "env": {"FNX_BATCH_STATS": "1"} if b > 1 else {},
                })

    if group in ("B", "all"):
        for b in (4, 8):
            cases.append({
                "name": f"B_nvlink_batchdraft1_p1024_b{b}",
                "group": "B",
                "transport": "nvlink",
                "exe": nv_exe,
                "batch": b,
                "prompt_len": 1024,
                "max_new": 256,
                "max_context": 65536,
                "env": {"FNX_BATCH_DRAFT": "1", "FNX_BATCH_STATS": "1"},
            })
            cases.append({
                "name": f"B_nvlink_nodraft_p1024_b{b}",
                "group": "B",
                "transport": "nvlink",
                "exe": nv_exe,
                "batch": b,
                "prompt_len": 1024,
                "max_new": 256,
                "max_context": 65536,
                "env": {"FNX_BATCH_DRAFTS": "0"},
            })

    if group in ("C", "all"):
        # Check if HostRing + batch_draft=1 gives fair comparison for 4/8 when B finished
        for transport, exe in (("nvlink", nv_exe), ("hostring", hr_exe)):
            for b in (1, 2, 4):
                cases.append({
                    "name": f"C_{transport}_p8192_b{b}",
                    "group": "C",
                    "transport": transport,
                    "exe": exe,
                    "batch": b,
                    "prompt_len": 8192,
                    "max_new": 192,
                    "max_context": 65536,
                    "env": {"FNX_BATCH_DRAFT": "1"} if b > 1 else {},
                })

    if group == "B_hr":
        for b in (4, 8):
            cases.append({
                "name": f"B_hostring_batchdraft1_p1024_b{b}",
                "group": "B_hr",
                "transport": "hostring",
                "exe": hr_exe,
                "batch": b,
                "prompt_len": 1024,
                "max_new": 256,
                "max_context": 65536,
                "env": {"FNX_BATCH_DRAFT": "1", "FNX_BATCH_STATS": "1"},
            })

    if group == "D_131k":
        cases.append({
            "name": "D_nvlink_131k_p8192_b8",
            "group": "D_131k",
            "transport": "nvlink",
            "exe": nv_exe,
            "batch": 8,
            "prompt_len": 8192,
            "max_new": 128,
            "max_context": 131072,
            "env": {"FNX_BATCH_DRAFT": "1"},
        })

    if launcher.is_file():
        for case in cases:
            case["env"].update(OMNITP_TRANSPORT=case["transport"], OMNITP_ARCH=arch, OMNITP_CARDS=str(cards))
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_single = sub.add_parser("single")
    p_single.add_argument("--exe", required=True)
    p_single.add_argument("--model", required=True)
    p_single.add_argument("--mtp", default="")
    p_single.add_argument("--profile", default="")
    p_single.add_argument("--batch", type=int, default=1)
    p_single.add_argument("--prompt-len", type=int, default=1024)
    p_single.add_argument("--max-new", type=int, default=256)
    p_single.add_argument("--max-context", type=int, default=65536)
    p_single.add_argument("--env", action="append", default=[])
    p_single.add_argument("--log-dir", default="")
    p_single.add_argument("--capture-text", action="store_true", help="include slot 0 text in the result")
    p_single.add_argument("--out", default="")
    p_single.add_argument("--timeout", type=int, default=180)
    p_single.add_argument("--sampling", default="temperature=0", help="Request fields, e.g. 'temperature=1 top_p=0.95 seed=42'")
    p_single.add_argument("--thinking", action="store_true")
    p_single.add_argument("--spec-min-p", type=float)
    p_single.add_argument("--conversation-cache-mib", type=int, default=0)

    p_suite = sub.add_parser("suite")
    p_suite.add_argument("--build-root", required=True)
    p_suite.add_argument("--arch", default="75")
    p_suite.add_argument("--cards", type=int, default=2)
    p_suite.add_argument("--model", required=True)
    p_suite.add_argument("--mtp", default="")
    p_suite.add_argument("--profile", default="")
    p_suite.add_argument("--group", default="A", choices=["A", "B", "B_hr", "C", "D_131k", "all"])
    p_suite.add_argument("--out", required=True)
    p_suite.add_argument("--log-dir", default="")
    p_suite.add_argument("--timeout", type=int, default=180)
    p_suite.add_argument("--batch-draft-c", choices=["auto", "0", "1"], default="auto")

    args = ap.parse_args()
    print(f"[OmniTP-bench] Loading tokenizer from GGUF: {args.model}", flush=True)
    t_tok = time.perf_counter()
    tok = ST.Tokenizer.from_gguf(args.model)
    print(f"[OmniTP-bench] Tokenizer ready in {time.perf_counter() - t_tok:.2f}s (vocab={len(tok.tokens)})", flush=True)

    if args.mode == "single":
        env_map: dict[str, str] = {}
        for item in args.env:
            if "=" not in item:
                raise SystemExit(f"Invalid --env {item!r}, expected KEY=VAL")
            k, v = item.split("=", 1)
            env_map[k] = v
        log_dir = pathlib.Path(args.log_dir) if args.log_dir else None
        slot0: list[int] | None = [] if args.capture_text else None

        def measure(*wave_args: Any) -> dict[str, Any]:
            return run_wave(*wave_args, capture_slot0=slot0)

        res = run_case(
            tok=tok,
            exe=args.exe,
            model=args.model,
            mtp=args.mtp or None,
            profile=args.profile or None,
            batch=args.batch,
            prompt_len=args.prompt_len,
            max_new=args.max_new,
            max_context=args.max_context,
            extra_env=env_map,
            log_dir=log_dir,
            case_name=f"single_b{args.batch}",
            timeout_s=args.timeout,
            sampling=args.sampling,
            thinking=args.thinking,
            measure=measure,
            extra_args=["--mtp-hnorm", "pooled", "--conversation-cache-mib", str(args.conversation_cache_mib)]
            + (["--spec-min-p", str(args.spec_min_p)] if args.spec_min_p is not None else []),
        )
        if slot0 is not None and res["status"] == "ok":
            res["slot0_text"] = tok.decode(slot0)
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        if args.out:
            save_json(pathlib.Path(args.out), res)
        return 0 if res.get("status") == "ok" else 1

    out_path = pathlib.Path(args.out)
    existing: dict[str, Any] = {"results": {}}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {"results": {}}
    results = existing.setdefault("results", {})

    cases = build_suite_cases(pathlib.Path(args.build_root), args.arch, args.cards, args.group)
    if args.group == "C" and args.batch_draft_c in ("0", "1"):
        for c in cases:
            if c["batch"] > 1:
                c["env"]["FNX_BATCH_DRAFT"] = args.batch_draft_c
    elif args.group == "C" and args.batch_draft_c == "auto":
        # Pick winning FNX_BATCH_DRAFT from B results if already recorded
        b4_0 = results.get("A_nvlink_p1024_b4", {}).get("steady_agg_tok_s", 0.0)
        b4_1 = results.get("B_nvlink_batchdraft1_p1024_b4", {}).get("steady_agg_tok_s", 0.0)
        best_val = "1" if b4_1 > b4_0 else "0"
        print(f"[OmniTP-bench] Auto-selected FNX_BATCH_DRAFT={best_val} for Group C (b4_0={b4_0}, b4_1={b4_1})", flush=True)
        for c in cases:
            if c["batch"] > 1:
                c["env"]["FNX_BATCH_DRAFT"] = best_val

    log_dir = pathlib.Path(args.log_dir) if args.log_dir else (out_path.parent / "logs")
    exit_code = 0
    for c in cases:
        name = c["name"]
        print(f"\n=== Running {name} (batch={c['batch']}, prompt={c['prompt_len']}, env={c['env']}) ===", flush=True)
        res = run_case(
            tok=tok,
            exe=c["exe"],
            model=args.model,
            mtp=args.mtp or None,
            profile=args.profile or None,
            batch=c["batch"],
            prompt_len=c["prompt_len"],
            max_new=c["max_new"],
            max_context=c["max_context"],
            extra_env=c["env"],
            log_dir=log_dir,
            case_name=name,
            timeout_s=args.timeout,
        )
        res["group"] = c["group"]
        res["transport"] = c["transport"]
        results[name] = res
        existing["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_json(out_path, existing)
        if res.get("status") == "ok":
            print(
                f" -> OK: steady={res['steady_agg_tok_s']} tok/s | post_admit={res['post_admit_agg_tok_s']} tok/s "
                f"| e2e={res['e2e_agg_tok_s']} tok/s | per_slot={res['per_slot_tok_s']} tok/s "
                f"| acc={res['accept_rate']:.3f} | vram_free={res['vram_free_mib']} | pauses={res['kv_pauses']}",
                flush=True,
            )
        else:
            exit_code = 1
            print(f" -> ERROR: {res.get('error', res.get('status', 'missing status'))}", flush=True)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
