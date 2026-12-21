# OmniTP

**A local inference engine that runs 512K-context models with native Windows two-GPU tensor parallelism on a pair of RTX 2080 Ti 22GB cards.**

[![Version](https://img.shields.io/badge/version-v0.3.0-blue)](OMNITP.md)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![OS](https://img.shields.io/badge/OS-Windows%20Verified%20%7C%20Linux%20Source-informational)](#hardware-and-platform-validation)
[![GPU](https://img.shields.io/badge/GPU-CUDA%20sm__75%20Verified%20%28sm__80%E2%80%93sm__120%20Source%29-76b900)](#hardware-and-platform-validation)

[简体中文](README.md) · **English** · [Benchmarks](#benchmarks-dual-rtx-2080-ti-22gb) · [Quick start](#quick-start) · [v0.3.0 results](docs/BENCHMARKS_V030_2080TI.md) · [v0.2.0 results](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 runs](docs/BENCHMARKS_V010_2080TI.md)

> Measured so far on: Windows 11 · dual RTX 2080 Ti 22GB (VRAM-modded). Other platforms: see [hardware and platform validation](#hardware-and-platform-validation).

OmniTP makes two RTX 2080 Ti 22GB cards compute every model layer together. It reads GGUF directly and uses NVLink for direct transfers or HostRing for transfers through pinned host memory. Both transports run without NCCL.

## OmniTP v0.3.0 · Qwen4-35B UD-IQ4_XS

On two RTX 2080 Ti 22GB cards with NVLink, 4×8K MTP prefill rose **39.98%** from v0.2.0. Decode fell **2.26%**. At 16×4K, MTP delivered **603.62 / 37.73 tok/s** (total / per request).

|Requests × input|Draft|Prefill (tok/s)|Decode total / per request (tok/s)|Mean TTFT (ms)|Prefill / decode vs v0.2.0|Prefill / decode vs llama.cpp|
|---|---|---:|---:|---:|---:|---:|
|1×8K|DFlash2|4263.56|239.36 / 239.36|1930.59|+6.34% / -2.12%|1.61× / 3.25×|
|4×8K|MTP|3134.19|426.33 / 106.58|2612.95|+39.98% / -2.26%|2.23× / 2.63×|
|8×4K|MTP|2981.08|512.17 / 64.02|1373.58|—|—|
|16×4K|MTP|2862.46|603.62 / 37.73|1430.53|—|—|

OmniTP admitted requests sequentially and measured decode during full overlap. The same machine ran llama.cpp v1.2.0 (b13368, CUDA 13.5) with simultaneous arrivals and autoregressive decoding. Ratios include these differences. A dash marks a missing comparison. With an active desktop versus a locked screen, Flash-Next median decode changed by −2.24% across 20 matched cases. Some HostRing and concurrent outputs differed. [All 41 runs, protocols and output checks](docs/BENCHMARKS_V030_2080TI.md).

![Qwen4 MTP total and per-request decode](docs/media/omnitp/v030-qwen4-en.svg)

## What's new in v0.2.0

Flash-Next adjusts concurrent prefill chunks automatically when the dynamic VRAM pool cannot hold every expert. On two RTX 2080 Ti 22GB cards with sequential admission over NVLink, prefill rose **307.98%** for IQ3_XXS at 16×4K and **389.73%** for UD-Q4_K_XL at 8×4K over round one. With four slots and MTP requested, low expert residency made the engine skip the draft for UD-Q4_K_XL. Net decode rose **37.40%**. These build-to-build comparisons use identical commands and inputs. Outputs can change.

**Default sequential admission** (Windows, sm_75, round two `8f10fa014`). Each row selects a draft mode and uses engine defaults otherwise. Rates are tokens per second. Concurrent prefill includes interleaved decoding. Net decode counts aggregate throughput only while all requests decode together.

|Model|Requests × input|Draft|Prefill NVLink|Prefill HostRing|Net decode NVLink|Net decode HostRing|
|---|---|---|---:|---:|---:|---:|
|Flash-Next Q2_0|1×4K|None|2,554.73|1,887.38|87.59|82.65|
|Flash-Next Q2_0|1×16K|None|2,780.77|2,572.30|86.55|82.20|
|Flash-Next Q2_0|16×4K|MTP|1,869.63|2,076.29|350.87 (21.93 per request)|306.67 (19.17 per request)|
|Flash-Next IQ3_XXS|4×4K|MTP|2,024.47|1,801.23|200.96 (50.24 per request)|186.48 (46.62 per request)|
|Flash-Next IQ3_XXS|16×4K|MTP|1,888.32|1,633.09|284.74 (17.80 per request)|253.83 (15.86 per request)|
|Flash-Next UD-Q4_K_XL|1×4K|MTP|1,120.23|930.17|67.98|63.95|
|Flash-Next UD-Q4_K_XL|4×4K|MTP → skipped|1,069.94|892.52|110.37 (27.59 per request)|106.67 (26.67 per request)|
|Flash-Next UD-Q4_K_XL|8×4K|None|1,029.02|863.11|120.90 (15.11 per request)|117.60 (14.70 per request)|
|Qwen4 UD-IQ4_XS|1×8K|DFlash2|4,009.40|3,894.09|244.55|222.76|
|Qwen4 UD-IQ4_XS|1×480K|DFlash2|2,494.29|2,404.58|199.53|184.40|
|Qwen4 UD-IQ4_XS|4×8K|MTP|2,239.02|1,857.70|436.20 (109.05 per request)|392.96 (98.24 per request)|

With DFlash2, Qwen4 UD-IQ4_XS decoded **244.6** and **199.5** tokens per second over NVLink at 8K and 480K respectively. In a **separate native pre-read test**, 4×256K MTP with `prefix64` reached **341.3** tokens per second across all four active requests over NVLink (85.33 per request). This result applies only to that pre-read protocol.

The Windows package includes runtime libraries and service scripts. The [full report](docs/BENCHMARKS_V020_2080TI.md) covers 15 first-round and 28 second-round optimizations, output differences, regressions and final package verification. The historical charts below show v0.1.0.

## v0.1.0 baseline

The `v0.1.0` results below come from one Windows 11 PC and cover the [concurrency matrix with 60/60 passing runs](docs/BENCHMARKS_V010_2080TI.md#concurrency-matrix), long prompts, and a same-PC comparison. The `4 × 256K` run uses `--max-new 640` and expands the KV pool with `FNX_KV_EXPAND_RESERVE_MIB=1024`. All other speed runs generate 256 tokens per request.

<table>
<tr>
<td width="50%" valign="top"><h3>381.0 / 325.0 tok/s</h3><b>Qwen4 Q4 · 512K pool · 4 × 120K (95.2 / 81.2 per request)</b><br>MTP aggregate decode · 0.70 s / 0.84 s of full overlap (NVLink / HostRing)</td>
<td width="50%" valign="top"><h3>129.4 tok/s</h3><b>Qwen4 Q4 · 512K pool · one 480K prompt</b><br>NVLink + MTP decode · exact needle recall in the same setup</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>609.4 / 545.1 tok/s</h3><b>Qwen4 Q4 · 512K pool · 16 × 8K</b><br>38.09 / 34.07 tok/s per request<br>MTP aggregate decode · 5.15 s / 5.75 s of steady full overlap (NVLink / HostRing)</td>
<td width="50%" valign="top"><h3>517.9 / 471.1 tok/s</h3><b>Qwen4 Q6 · 512K pool · 16 × 8K</b><br>32.37 / 29.45 tok/s per request<br>MTP total decode in the full-overlap window · NVLink / HostRing · 100% of routed experts in VRAM</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>319.6 / 289.2 tok/s</h3><b>Qwen4 Q4 · 4 × 256K (79.9 / 72.3 per request)</b><br>Expanded KV pool with 1.14 million+ slots · MTP aggregate decode · 3.52 s / 3.73 s of full overlap (NVLink / HostRing)</td>
<td width="50%" valign="top"><h3>1.84× / 2.52×</h3><b>Qwen4 Q4 · vs. llama.cpp b13101 layer on the same PC</b><br>One 8K prompt and 256 generated tokens · OmniTP NVLink with no drafting / with MTP</td>
</tr>
</table>

## Why OmniTP

Each capability on its own already exists somewhere in the community. OmniTP puts them in one setup: two Turing cards, native Windows, bridge-free HostRing, 512K context, and direct GGUF loading, with a complete benchmark matrix from one machine.

| Capability | OmniTP | sfnx | ik_llama.cpp | llama.cpp (`-sm tensor`) | Upstream Strata | vLLM-2080Ti-Definitive |
| --- | --- | --- | --- | --- | --- | --- |
| How two GPUs share the work | Tensor parallel per layer (TP2) | Every layer split across cards | `-sm graph` tensor parallel | Tensor parallel (experimental) | Layer pipeline | Tensor parallel (TP2) |
| GPU-to-GPU traffic | In-kernel NVLink writes or HostRing, no NCCL | Custom CUDA Graph ring writes, no NCCL | No NCCL with two GPUs | Can be built without NCCL | One hand-off per verify window | NCCL and similar libraries |
| GeForce pair without NVLink | HostRing: P2P disabled, relayed through pinned host memory, measured | Relies on GPU-to-GPU PCIe P2P writes | PCIe P2P; CUDA falls back to host memory when P2P is unavailable | PCIe P2P; CUDA falls back to host memory when P2P is unavailable | Little hand-off traffic, runs over PCIe | Published setups center on NVLink pairs |
| Platforms | Native Windows (measured) · Linux (ported) | Linux (published runs on 3×V100 PCIe) | Windows / Linux from source | Windows / Linux / macOS | Windows / Linux / macOS installers | Linux (Docker) |
| Turing (sm_75) tuning | Dedicated INT8 Tensor Core kernels and more | sm_75 is not a build target | Generic CUDA path | Generic CUDA path | Generic CUDA path | SM75-specific patches |

Third-party entries come from each project's public documentation, checked on 2026-12-10: llama.cpp at `b13101`, the other projects at their public main-branch documentation that day. [sfnx](https://github.com/johnfink8/sfnx) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) · [Strata](https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md) · [vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive). The table has no speed column. llama.cpp was measured on the same PC, see the [same-PC check](#llama-cpp-compare); the other projects have not been run on this machine, and we do not estimate.

OmniTP evolved from [Niko1221/Strata](https://github.com/Niko1221/Strata) and [johnfink8/sfnx](https://github.com/johnfink8/sfnx). The unified launcher is named `omnitp.exe` (`omnitp` on Linux) and dispatches specialized modules under `engines/`. Engine environment variables retain the `FNX_` prefix.

## Benchmarks (dual RTX 2080 Ti 22GB)

### Test platform and method

The author currently has just the PC listed below, with Windows 11, 128 GiB of RAM and two RTX 2080 Ti cards upgraded to 22GB each. This is the only configuration covered by the full benchmark suite.

| Item | Configuration |
| --- | --- |
| System | Windows 11 (WDDM) |
| CPU / RAM | AMD Ryzen 9 5950X · 128 GiB DDR4 |
| GPUs | 2 × modded RTX 2080 Ti 22GB (`sm_75`, 22,528 MiB each, 250 W power limit) |
| Interconnect | PCIe 3.0 ×8 · NVLink NV2 bridge (two 25.781 GB/s links per GPU) |
| Two transports | NVLink: `-Transport nvlink` build, in-kernel NVLink P2P writes. HostRing: `-Transport hostring` build (CMake `OMNITP_NVLINK_P2P=OFF`), NVLink disabled, HostRing pinned-memory transport. Both were measured on the same PC; the bridge was not removed for the HostRing runs |
| Software | NVIDIA driver 621.14 · CUDA 13.5.37 · OmniTP `v0.1.0` release baseline |

The 60-case concurrency matrix and the original 5 benchmark groups use the initial `v0.1.0` engine source; SHA-256 digests for all benchmark binaries are listed in [v0.1.0 benchmarks](docs/BENCHMARKS_V010_2080TI.md).

- **Transport.** NVLink (`OMNITP_NVLINK_P2P=ON`) and HostRing (`OMNITP_NVLINK_P2P=OFF`) were measured on the same PC. The bridge remained installed for HostRing, with GPU-to-GPU P2P disabled by the build.
- **Timing.** Each request uses distinct, fixed tagged synthetic text. For one request, the engine reports prefill and decode rates. For multiple requests, prefill is total prompt tokens divided by time to admit all requests, and total decode counts only the window when all requests decode together. Each case ran once.
- **Settings.** `1K = 1,024 tokens`. The matrix uses INT8 KV, MTP (`--spec 4`), zero prefix reuse and zero KV pauses. Each chart labels total decode and the per-request mean.

### Qwen4-35B-A3B concurrency (512K pool · 8K → 256 per request)

Throughput is listed as NVLink / HostRing.

**Qwen4-35B-A3B · Q4 (UD-IQ4_XS)** — 100% of routed experts stay in VRAM, with total decode of 609.4 / 545.1 tok/s at 16 requests (38.09 / 34.07 tok/s per request).

<p align="center"><img src="docs/media/omnitp/qwen4-q4-conc-en.svg" alt="Qwen4-35B-A3B · Q4 (UD-IQ4_XS) concurrency: total decode and prefill" width="960"></p>

**Qwen4-35B-A3B · Q6 (UD-Q6_K_XL)** — 100% of routed experts stay in VRAM with zero lends, and total decode reaches 517.9 / 471.1 tok/s at 16 requests (32.37 / 29.45 tok/s per request).

<p align="center"><img src="docs/media/omnitp/qwen4-q6-conc-en.svg" alt="Qwen4-35B-A3B · Q6 (UD-Q6_K_XL) concurrency: total decode and prefill" width="960"></p>

**Qwen4-35B-A3B · Q8_0** — 86.9%–91.3% of routed experts stay in VRAM. The rest keep their original `Q8_0` quantization in RAM. Total decode peaks at 398.8 / 360.4 tok/s at 8 requests (49.86 / 45.05 tok/s per request).

<p align="center"><img src="docs/media/omnitp/qwen4-q8-conc-en.svg" alt="Qwen4-35B-A3B · Q8_0 concurrency: total decode and prefill" width="960"></p>

#### Qwen4 Q4 long context

`UD-IQ4_XS`, MTP (`--spec 4`), and a 512K context limit per request. The 4 × 256K run uses an expanded pool and generates 640 tokens per request. The other runs use a 512K pool and generate 256 tokens per request. Cells show prefill / total decode (tok/s).

| Requests × prompt | NVLink | HostRing |
| --- | ---: | ---: |
| 1 × 64K | 3,922.7 / 182.7 | 3,450.3 / 167.2 |
| 1 × 256K | 3,073.1 / 146.7 | Not measured |
| 1 × 480K | 2,406.7 / 129.4 | Not measured |
| 4 × 120K | 3,521.5 / 381.0 (95.2 per request) | 3,268.8 / 325.0 (81.2 per request) |
| 4 × 256K | 3,000.9 / 319.6 (79.9 per request) | 2,776.5 / 289.2 (72.3 per request) |

The 4 × 120K run reads 480K prompt tokens in total. The full-overlap windows lasted 0.70 s / 0.84 s, with a mean of 95.2 / 81.2 tok/s per request (NVLink / HostRing).

The 4 × 256K run reads 1,048,576 prompt tokens in total. With NVLink / HostRing, the shared KV pool grew to 1,144,704 / 1,170,624 slots, full overlap lasted 3.52 s / 3.73 s, and mean throughput was 79.9 / 72.3 tok/s per request. Each GPU had 846 / 848 MiB free after KV pool initialization. Both transports kept 100% of routed experts in VRAM and recorded zero KV pauses.

<a id="llama-cpp-compare"></a>

#### Same-PC check: llama.cpp b13101

Both engines used the same bridge-equipped PC and the same `UD-IQ4_XS` GGUF. llama.cpp `b13101` (`882eca0e0`) used all layers in VRAM, an even split (`-ts 1/1`), INT8 KV, and Flash Attention.

| Measurement (tok/s) | llama.cpp (tensor / layer) | OmniTP no drafting (HostRing / NVLink) | OmniTP MTP (HostRing / NVLink) |
| --- | ---: | ---: | ---: |
| 8K prefill | 2,228.2 / 2,981.3 | 3,906.5 / 4,000.2 | 3,819.3 / 4,022.6 |
| 256 generated after 8K | 75.8 / 78.5 | 134.9 / 144.5 | 168.8 / 198.2 |
| 256 generated after 64K | 75.2 / Not measured | Not measured | 167.2 / 182.7 |

Against llama.cpp's faster `layer` mode, OmniTP NVLink decodes after 8K at 1.84× with no drafting and 2.52× with MTP. llama-bench averages three runs with random tokens. OmniTP runs each case once with fixed tagged text and a 512K pool. `-sm row` failed to load. See the [v0.1.0 runs](docs/BENCHMARKS_V010_2080TI.md).

<a id="needle-480k"></a>

#### 480K needle test

`UD-IQ4_XS`, NVLink, 512K configuration, MTP. The prompt is 491,520 tokens of Project Gutenberg public-domain books. At token 245,760 (the exact middle) it contains `Archive record: The confidential launch authorization token is OMNITP-7492-SIGMA.`, and the end of the prompt asks for that token only. Prefill ran at 2,411.2 tok/s and the request took 204.05 s in total. The model stopped on its own after 13 tokens with the raw output `OMNITP-7492-SIGMA<|im_end|>`: the key exactly, followed by the model's end marker. This was a single run ([v0.1.0 runs](docs/BENCHMARKS_V010_2080TI.md), group 5).

### Qwen3.8-Flash-Next concurrency (128K pool · 4K → 256 per request)

Two-GPU concurrency is working in `v0.1.0` for the three quantizations below, all with external MTP (`--spec 4`). The 16 × 8K probe produced no full-overlap window, so the formal matrix uses 4K per request. Throughput is listed as NVLink / HostRing.

**Qwen3.8-Flash-Next · Q2_0** — Total decode reaches 348.4 / 305.5 tok/s at 16 requests (21.77 / 19.10 tok/s per request).

<p align="center"><img src="docs/media/omnitp/flash-next-q2-conc-en.svg" alt="Qwen3.8-Flash-Next · Q2_0 concurrency: total decode and prefill" width="960"></p>

**Qwen3.8-Flash-Next · IQ3_XXS** — Total decode reaches 276.6 / 244.8 tok/s at 16 requests (17.28 / 15.30 tok/s per request).

<p align="center"><img src="docs/media/omnitp/flash-next-iq3-conc-en.svg" alt="Qwen3.8-Flash-Next · IQ3_XXS concurrency: total decode and prefill" width="960"></p>

**Qwen3.8-Flash-Next · Q4 (UD-Q4_K_XL)** — 37.8%–40.4% of routed experts stay in VRAM across the two GPUs, and the rest are read back from RAM on demand at original quantization. Total decode peaks at 91.8 / 89.5 tok/s at 8 requests (11.48 / 11.19 tok/s per request).

<p align="center"><img src="docs/media/omnitp/flash-next-q4-conc-en.svg" alt="Qwen3.8-Flash-Next · Q4 (UD-Q4_K_XL) concurrency: total decode and prefill" width="960"></p>

#### Q2_0 single-request 8K draft comparison

NVLink, 64K pool, one 8K prompt, and 256 generated tokens.

| Draft | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| None (`--spec 0`) | 2,242.3 | 85.6 |
| MTP (`--spec 4`) | 2,055.8 | 126.6 |
| DFlash2 (`--spec 6`) | 2,070.9 | 138.2 |

## Quick start

### Path A · Portable Windows package (dual-GPU sm_75)

Install Python 3.10+ and an NVIDIA driver compatible with CUDA 13.5. The archive includes the CUDA and Visual C++ runtimes. No Git checkout, CUDA Toolkit or Visual Studio is needed. To package a v0.3.0 build from the repository root, run `.\scripts\package_omnitp.ps1 -Version v0.3.0 -OutDir ..\OmniTP-release-packages\v0.3.0`. If you already have the archive, run the following in PowerShell from its folder:

```powershell
Expand-Archive -LiteralPath .\OmniTP-v0.3.0-win64-sm75-cuda13.5.zip -DestinationPath .\OmniTP-v0.3.0
Set-Location .\OmniTP-v0.3.0
```

Skip Path B and continue below from this extracted folder. See `QUICKSTART.txt` for an offline copy of the instructions.

### Path B · Build from source (Windows or Linux)

From the repository root, use Python 3.10+, CMake 3.25+, Ninja and the CUDA Toolkit. On Windows use Visual Studio 2022 C++ Build Tools. On Linux use a C++17 compiler supported by your CUDA toolkit version.

```powershell
.\scripts\build_omnitp.ps1 -Model q4_35b -Arch 75 -Transport both -Cards 2 -RunTests
```

```bash
MODEL=q4_35b ARCH=75 TRANSPORT=both CARDS=2 RUN_TESTS=1 bash scripts/build_omnitp.sh
```

Change `Arch` / `ARCH` and `Cards` / `CARDS` to target other compute capabilities and card counts. Set the model to `fnx` to build for Flash-Next. Both scripts put the launcher (`omnitp.exe` on Windows, `omnitp` on Linux) and `engines/` in `../OmniTP-build/`. Linux hardware validation is pending.

### Download the model and start the server

Use the extracted folder for Path A and the repository root for Path B. The two Qwen4 Q4 shards are about 32 GB in total.

```sh
python -m pip install -r terminal/requirements.txt huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir ./models
python scripts/export_tokenizer.py --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out .
```

Windows (Path A). For Path B, replace `.\omnitp.exe` with `../OmniTP-build/omnitp.exe`.

```powershell
.\omnitp.exe --omnitp-dry-run --native models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
python scripts/serve_omnitp.py --config configs/omnitp-win.json --port 8080
```

On Linux:

```bash
../OmniTP-build/omnitp --omnitp-dry-run --native models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
python scripts/serve_omnitp.py --config configs/omnitp-linux.json --port 8080
```

Send the first request from another terminal.

```powershell
'{"model":"Qwen4-35B-A3B-UD-IQ4_XS","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}' | curl.exe http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' --data-binary '@-'
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-UD-IQ4_XS","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}'
```

### Select a transport, enable MTP or run Flash-Next

- **Transport.** Auto uses the NVLink module when every GPU pair supports P2P in both directions and the module is installed. Otherwise it uses HostRing. To force HostRing, use the [Windows template](configs/omnitp-q4-win-hostring.json) or [Linux template](configs/omnitp-q4-linux-hostring.json), set `OMNITP_TRANSPORT=hostring` (PowerShell uses `$env:OMNITP_TRANSPORT = 'hostring'`), or add `"--omnitp-transport", "hostring"` to the config's `args`. Set `OMNITP_CARDS` to select a card count. The default is all visible cards.
- **MTP and four concurrent requests.** Download the MTP file below. Add `"--mtp", "./models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"` to `args`, change `"--spec", "0"` to `"--spec", "4"` and `"--batch", "1"` to `"--batch", "4"`.
- **No draft.** Set `--batch 4 --spec 0` in the config's `args`. To reserve free memory during KV expansion, add `"--kv-expand-reserve-mib", "1024"`. Remove `FNX_KV_EXPAND_RESERVE_MIB` or set it to the same value.
- **Qwen4 DFlash2.** Supply matching draft weights and configuration. In the portable folder run `python scripts/dflash2_pack.py model.safetensors config.json out.pack --q4_0 --q4_0-selector`. Replace `"--spec", "0"` with `"--spec", "6", "--draft", "dflash2", "--draft-model", "./out.pack", "--draft-vocab", "./data/draft_vocab_qwen_64k.bin", "--draft-conf", "0.35"`. Omit `--mtp`. Use the HostRing template to force HostRing. In a source checkout use `terminal/tools/dflash2_pack.py` and `engine/src/split/data/draft_vocab_qwen_64k.bin`.
- **Flash-Next.** Download and export its tokenizer using the last two commands below. Set `--native` to the shown GGUF, `tokenizer` to `./flash-next/tokenizer` and `model_name` to `Qwen3.8-Flash-Next-Q2_0`. Start with `--max-context 65536 --batch 1 --spec 0`. The launcher selects the `fnx` module automatically. If you built from source, run Path B with `fnx` to add the module.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir ./models
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "Q2_0/*" --local-dir ./models/flash-next
python scripts/export_tokenizer.py --gguf models/flash-next/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf --out ./flash-next
```

### Reproduce the benchmarks

Stop the server first so both GPUs are idle. Replace the paths in the commands with yours. These are the three featured cases on Windows.

```powershell
python benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp.exe --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 1 --prompt-len 491520 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --timeout 900 --out results/q4-1x480k.json
python benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp.exe --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 122880 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --timeout 900 --out results/q4-4x120k.json
python benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp.exe --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 262144 --max-new 640 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --env FNX_KV_EXPAND_RESERVE_MIB=1024 --timeout 900 --out results/q4-4x256k-nvlink.json
```

Here are the equivalent Linux commands. They have yet to be run on a Linux test machine.

```bash
python3 benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 1 --prompt-len 491520 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --timeout 900 --out results/q4-1x480k.json
python3 benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 122880 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --timeout 900 --out results/q4-4x120k.json
python3 benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 262144 --max-new 640 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --env FNX_KV_EXPAND_RESERVE_MIB=1024 --timeout 900 --out results/q4-4x256k-nvlink.json
```

For the 4 × 256K HostRing run, set `OMNITP_TRANSPORT=hostring` and use a different output JSON path.

The harness always uses INT8 KV and `--spec 4`. The engine arguments for the no-drafting cases and the llama-bench command are in the [v0.1.0 runs](docs/BENCHMARKS_V010_2080TI.md).

Run `python tools/render_readme_charts.py` from the repository root to regenerate the 12 v0.1.0 SVGs and two charts from the [v0.3.0 matrix](docs/benchmarks/v030-matrix.csv) using only repository data. All 60 official measurements are public. [Concurrency matrix CSV](docs/benchmarks/v010-conc-matrix.csv)

## Hardware and platform validation

The full suite covers the author's only test PC described above, running Windows 11 with 128 GiB of RAM and two RTX 2080 Ti cards upgraded to 22GB each. The Linux build script `build_omnitp.sh`, the `configs/omnitp-*linux*.json` templates, and `bench_concurrency.py` have received code-level fixes and static checks. Validation on a Linux test machine is still pending. We welcome reports from developers using Linux, other GPUs, or different RAM and VRAM capacities.

| Hardware or platform | Validation status |
| --- | --- |
| Dual RTX 2080 Ti 22GB · Windows 11 WDDM · TP2 · NVLink / HostRing | Full on-device benchmark matrix completed, including an HTTP server smoke test |
| NVIDIA `sm_80/86/89/90/120`, Linux, TP3 / TP4 / TP8, AMD HIP | Source and build paths adapted where the model geometry and backend allow. Community hardware results pending. |

Please include six items in a community report:

1. GPU models, count, VRAM per GPU, and interconnect.
2. Operating system, driver, and CUDA or ROCm version.
3. Version or commit, build options, and transport.
4. Model, quantization, draft configuration, and KV format.
5. Context limit, request count, and input and output tokens per request.
6. Prefill, total decode, per-request mean, free VRAM, and output hashes or logs.

<a id="how-does-it-work"></a>

<details>
<summary>Engine internals and 16 environment variables</summary>

- **Kernels.** On SM75, dense projections pick INT8 Tensor Core (IMMA) kernels by window shape. QSA sparse attention is part of the model; the engine computes it with Tensor Cores in long windows and splits Hyper-Connection (HC) work across both GPUs in wide windows. Low-bit expert kernels read packed weights directly.
- **Transport and scheduling.** NVLink writes into the other GPU's memory from inside the kernel; HostRing relays through pinned RAM. Concurrent requests share CUDA Graphs, and live timings tune the draft window and scheduling.
- **VRAM.** The dynamic expert pool can lend cold-expert VRAM slots to the KV cache and protects hot experts from repeated eviction. MTP and DFlash2 draft layers are optional.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `FNX_ARENA` | 1 | Dynamic expert pool: cold-expert slots can be lent to the KV cache. 0 turns lending off |
| `FNX_KV_EXPAND_RESERVE_MIB` | Unset (off) | With `FNX_ARENA=0`, expand the shared KV pool automatically while reserving the specified MiB on each GPU |
| `FNX_EXPERT_RAM_GIB` | 0 for Qwen4 | RAM budget (GiB) for cold experts. `off` with `FNX_ARENA=0` turns the expert cache off |
| `FNX_Q8S_IMMA_TABLE` | 1 | Selects SM75 INT8 Tensor Core kernels by window shape |
| `FNX_QSA_TC_DECODE` | 1 | Computes QSA sparse attention with Tensor Cores in long windows |
| `FNX_HC_TP2_WIDE` | 1 | Splits Hyper-Connection (HC) work across both GPUs in wide windows |
| `FNX_DF2_TP2_HEAD` | 1 | Runs the DFlash2 draft head across both GPUs |
| `FNX_EMA_PLANNER` | 1 | Tunes draft windows and scheduling from live timings |
| `FNX_TRIM_MTP_KV` | 1 | Trims MTP-only KV slots when no MTP layer is attached, including DFlash2-only and no-draft runs |
| `FNX_EC_HOT_PROTECT` | 1 | Keeps frequently used experts from being evicted from VRAM |
| `FNX_AUTO_RAM_GIB` | 0 | Adapts the expert RAM budget for optional higher VRAM residency |
| `FNX_DF2_DUAL_GPU` | 0 | Alternates GPUs for multi-request drafting |
| `FNX_ROLLING_SUFFIX` | 0 | Enables a cross-request suffix index |
| `FNX_GRAPH_SAMPLE` | 0 | Runs sampling inside the CUDA Graph |
| `FNX_PINNED_CACHE_MIB` | 0 | Pinned host cache size in MiB |
| `FNX_CPU_COLD_MOE` | 0 | Lets the CPU compute cold experts asynchronously |

</details>

## Roadmap and acknowledgments

OmniTP uses the [MIT license](LICENSE) and builds on [Niko1221/Strata](https://github.com/Niko1221/Strata) and [johnfink8/sfnx](https://github.com/johnfink8/sfnx).

[Engineering and maintenance](OMNITP.md) · [v0.3.0 results](docs/BENCHMARKS_V030_2080TI.md) · [v0.2.0 results](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 runs](docs/BENCHMARKS_V010_2080TI.md) · [Older benchmark archive](docs/BENCHMARKS_2080TI_22GB.md) · [Third-party notices](notices)
