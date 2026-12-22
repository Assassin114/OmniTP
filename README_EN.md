# OmniTP

**A local inference engine that runs 512K-context models with native Windows two-GPU tensor parallelism on a pair of RTX 2080 Ti 22GB cards.**

[![Version](https://img.shields.io/badge/version-v0.2.0-blue)](OMNITP.md)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![OS](https://img.shields.io/badge/OS-Windows%20Verified%20%7C%20Linux%20Source-informational)](#hardware-and-platform-validation)
[![GPU](https://img.shields.io/badge/GPU-CUDA%20sm__75%20Verified%20%28sm__80%E2%80%93sm__120%20Source%29-76b900)](#hardware-and-platform-validation)

[简体中文](README.md) · **English** · [Benchmarks](#peak-comparison) · [Quick start](#quick-start) · [v0.2.0 results](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 runs](docs/BENCHMARKS_V010_2080TI.md)

> Measured so far on: Windows 11 · dual RTX 2080 Ti 22GB (VRAM-modded). Other platforms: see [hardware and platform validation](#hardware-and-platform-validation).

OmniTP makes two RTX 2080 Ti 22GB cards compute every model layer together. It reads GGUF directly and uses NVLink for direct transfers or HostRing for transfers through pinned host memory. Both transports run without NCCL.

<a id="peak-comparison"></a>

## OmniTP v0.2.0 · Same-PC Peak Comparison (2 × RTX 2080 Ti 22GB)

OmniTP beat tuned Strata on total decode in **all 14 workloads** where both filled every slot (**1.08×–1.90×**). It led on prefill in 13 (**1.38×–2.75×**). On **IQ4 1×256K**, Strata's fastest decode configuration had faster prefill at **4076.20** versus 3346.95 tok/s (OmniTP **0.82×**). On **IQ4 16×4K**, tuned Strata could open only 14 slots.

OmniTP delivered **1.31×–4.74×** the total decode throughput of stock Strata (12 full batches) and **2.16×–12.62×** that of llama.cpp (15). Each cell lists **prefill / total decode / decode per request** (tok/s) **/ mean TTFT** (ms). The last three columns divide OmniTP by each baseline for **prefill / total decode**. DF2 means DFlash2, AR means no draft and 2G means two groups. Arrows show requested and available slots. Dashes indicate missing results.

![Seven peak workloads](docs/media/omnitp/v020-framework-compare-en.svg)

OmniTP v0.2.0 (`abaa57cea`, NVLink TP2) and Strata v0.2.37 (PP2, Qwen4 0.1.89 and Flash-Next 0.1.84) admitted requests sequentially and could use speculative decoding. llama.cpp v1.2.0 (b13368) received simultaneous requests and decoded autoregressively. Each peak is the entire run with the highest total decode rate, including its actual draft mode. These single runs on an active Windows desktop include scheduling effects and run-to-run variation. [Methods, fallbacks and matched drafts](docs/BENCHMARKS_V020_2080TI.md) · [CSV](docs/benchmarks/v020-framework-compare.csv)

|Workload|OmniTP peak|Strata peak|Strata default|llama.cpp|vs. Strata peak|vs. Strata default|vs. llama.cpp|
|---|---|---|---|---|---|---|---|
|IQ4 1×8K|4282.06 / 241.58 / 241.58 / 1921.58<br>DF2 C1|2422.52 / 145.58 / 145.58 / 3409.84<br>DF2 d15|2472.09 / 137.27 / 137.27 / 3342.32<br>DF2 A1|2648.40 / 73.57 / 73.57 / 3093.18<br>AR -ngl 99|1.7676× / 1.6594×|1.7322× / 1.7599×|1.6168× / 3.2838×|
|IQ4 1×256K|3346.95 / 200.00 / 200.00 / 78372.13<br>DF2 C2|4076.20 / 142.71 / 142.71 / 64342.32<br>DF2 B2|4362.99 / 125.31 / 125.31 / 60120.39<br>DF2 A2|2423.49 / 58.36 / 58.36 / 108168.10<br>AR -ngl 99|0.8211× / 1.4014×|0.7671× / 1.5960×|1.3810× / 3.4267×|
|IQ4 4×8K|3189.10 / 430.58 / 107.64 / 2567.90<br>MTP C3|2196.98 / 329.15 / 82.29 / 3616.03<br>2G MTP pipeKV3|635.62 / 114.97 / 28.74 / 12755.46<br>2G AR A3|1402.95 / 161.91 / 40.48 / 17003.34<br>AR -ngl 99|1.4516× / 1.3082×|5.0173× / 3.7452×|2.2731× / 2.6594×|
|IQ4 8×4K|3022.32 / 517.25 / 64.66 / 1354.81<br>MTP C4|2198.01 / 396.01 / 49.50 / 1776.11<br>2G AR peakPP4|8→5|2597.67 / 222.02 / 27.75 / 8450.90<br>AR -ngl 99|1.3750× / 1.3062×|—|1.1635× / 2.3298×|
|IQ4 16×4K|2904.06 / 612.96 / 38.31 / 1410.01<br>MTP C5|16→14|16→5|2609.73 / 283.84 / 17.74 / 14607.28<br>AR -ngl 99|—|—|1.1128× / 2.1595×|
|Q8 1×4K|3801.74 / 191.92 / 191.92 / 1086.21<br>MTP C6|1440.58 / 100.99 / 100.99 / 2875.08<br>MTP q04|1627.46 / 91.65 / 91.65 / 2553.58<br>MTP A6|2534.07 / 69.82 / 69.82 / 1616.37<br>AR -ngl 99|2.6390× / 1.9004×|2.3360× / 2.0941×|1.5003× / 2.7488×|
|Q8 8×4K|2784.26 / 423.58 / 52.95 / 1470.66<br>MTP C7|1408.17 / 275.46 / 34.43 / 2825.68<br>2G MTP pipeKV7|8→5|2551.09 / 190.49 / 23.81 / 8402.06<br>AR -ngl 99|1.9772× / 1.5377×|—|1.0914× / 2.2237×|
|Q2 1×4K|2466.43 / 121.59 / 121.59 / 1674.44<br>MTP altC1|997.13 / 86.76 / 86.76 / 4136.21<br>MTP altS1|985.90 / 69.53 / 69.53 / 4186.04<br>AR A1|1044.72 / 52.33 / 52.33 / 3920.68<br>AR -ngl 99|2.4735× / 1.4015×|2.5017× / 1.7487×|2.3609× / 2.3235×|
|Q2 1×8K|2467.02 / 132.13 / 132.13 / 3334.73<br>DF2 C2|1166.54 / 93.86 / 93.86 / 7051.74<br>DF2 d00|1160.06 / 92.31 / 92.31 / 7097.23<br>DF2 A2|1139.81 / 51.95 / 51.95 / 7187.19<br>AR -ngl 99|2.1148× / 1.4077×|2.1266× / 1.4314×|2.1644× / 2.5436×|
|Q2 4×4K|2193.23 / 239.82 / 59.95 / 1867.15<br>MTP C3|863.86 / 207.89 / 51.97 / 4598.57<br>2G MTP b06|919.89 / 179.43 / 44.86 / 4308.20<br>2G AR A3|1085.59 / 106.91 / 26.73 / 11952.57<br>AR -ngl 99|2.5389× / 1.1536×|2.3842× / 1.3366×|2.0203× / 2.2431×|
|Q2 16×4K|1820.75 / 344.03 / 21.50 / 2249.21<br>MTP C4|879.78 / 225.34 / 14.08 / 4547.57<br>2G AR pipeKV4|240.79 / 72.64 / 4.54 / 16872.83<br>2G AR A4|1041.88 / 143.05 / 8.94 / 36351.36<br>AR -ngl 99|2.0696× / 1.5267×|7.5616× / 4.7361×|1.7476× / 2.4049×|
|IQ3 1×4K|2178.72 / 102.97 / 102.97 / 1897.51<br>MTP C5|856.56 / 73.31 / 73.31 / 4814.21<br>MTP A5|856.56 / 73.31 / 73.31 / 4814.21<br>MTP A5|306.37 / 12.64 / 12.64 / 13369.46<br>AR -ngl 38|2.5436× / 1.4046×|2.5436× / 1.4046×|7.1114× / 8.1468×|
|IQ3 4×4K|1993.98 / 196.93 / 49.23 / 2053.78<br>MTP C6|725.31 / 180.22 / 45.05 / 5518.55<br>2G MTP i06|733.42 / 150.19 / 37.55 / 5447.34<br>2G AR A6|328.35 / 22.73 / 5.68 / 40068.04<br>AR -ngl 38|2.7491× / 1.0927×|2.7187× / 1.3112×|6.0727× / 8.6644×|
|XL 1×16K|2157.27 / 54.41 / 54.41 / 7665.20<br>AR C7|980.93 / 43.06 / 43.06 / 16738.68<br>AR xl15|972.90 / 24.17 / 24.17 / 16878.34<br>AR A7|87.58 / 4.31 / 4.31 / 187084.55<br>AR -ngl 21|2.1992× / 1.2636×|2.2174× / 2.2511×|24.6333× / 12.6157×|
|XL 4×4K|1065.49 / 107.01 / 26.75 / 3843.79<br>AR C8|448.04 / 99.47 / 24.87 / 9004.64<br>2G AR peakPP8|408.69 / 80.07 / 20.02 / 9870.94<br>2G AR A8|91.66 / 10.96 / 2.74 / 143902.75<br>AR -ngl 21|2.3781× / 1.0758×|2.6071× / 1.3365×|11.6240× / 9.7679×|

## OmniTP v0.2.0 · 41 Default Runs and Six Key Changes

The separate 41-run matrix used build `81c7b1477` with defaults (23 Flash-Next and 18 Qwen4 runs). The table shows Qwen4 UD-IQ4_XS MTP. Changes are relative to **early research build `8f10fa014`** on a locked desktop. The new runs used an active desktop. Flash-Next median decode fell 2.24% across 20 matched cases. Some HostRing and concurrent outputs differed. [Full matrix and token matches](docs/BENCHMARKS_V020_2080TI.md)

|Transport · batch × input|Prefill (tok/s)|Decode total / per request (tok/s)|Mean TTFT (ms)|Prefill / decode change|
|---|---|---|---|---|
|NVLink 4×8K|3134.19|426.33 / 106.58|2612.95|+39.98% / -2.26%|
|NVLink 16×4K|2862.46|603.62 / 37.73|1430.53|— / —|
|HostRing 4×8K|2539.56|387.55 / 96.89|3225.06|+36.70% / -1.38%|
|HostRing 16×4K|2236.11|539.87 / 33.74|1831.29|— / —|

![Qwen4 total and per-request decode](docs/media/omnitp/v020-qwen4-en.svg)

Six optimizations are on by default. Set any switch to `0` to disable it.

- `FNX_Q8_KV_GUARD` · Reserve space for Q8 KV growth
- `FNX_PF_DYN_PASS` · Size prefill chunks dynamically
- `FNX_Q4_CONC_ADAPT` · Adapt Qwen4 admission timing
- `FNX_Q4_ATTN_SMEM_REUSE` · Reuse shared memory for Qwen4 attention
- `FNX_PF_HR_SPLIT_NK1` · Pipeline single-block HostRing prefill
- `FNX_PF_HR_SMALL_1HOP` · Use one hop for small HostRing chunks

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

Third-party entries come from each project's public documentation, checked on 2026-12-10: llama.cpp at `b13101`, the other projects at their public main-branch documentation that day. [sfnx](https://github.com/johnfink8/sfnx) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) · [Strata](https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md) · [vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive). The table has no speed column. The [same-PC tests](#peak-comparison) covered Strata v0.2.37 and llama.cpp v1.2.0 in layer mode. The other projects were not benchmarked here.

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

Install Python 3.10+ and an NVIDIA driver compatible with CUDA 13.5. The archive includes the CUDA and Visual C++ runtimes. No Git checkout, CUDA Toolkit or Visual Studio is needed. To package a v0.2.0 build from the repository root, run `.\scripts\package_omnitp.ps1 -Version v0.2.0 -OutDir ..\OmniTP-release-packages\v0.2.0`. If you already have the archive, run the following in PowerShell from its folder:

```powershell
Expand-Archive -LiteralPath .\OmniTP-v0.2.0-win64-sm75-cuda13.5.zip -DestinationPath .\OmniTP-v0.2.0
Set-Location .\OmniTP-v0.2.0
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

Run `python tools/render_readme_charts.py` to regenerate 12 historical SVGs from the [60-run matrix](docs/benchmarks/v010-conc-matrix.csv) and four bilingual charts from the [framework comparison](docs/benchmarks/v020-framework-compare.csv) and [default matrix](docs/benchmarks/v020-matrix.csv).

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

[Engineering and maintenance](OMNITP.md) · [v0.2.0 results](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 runs](docs/BENCHMARKS_V010_2080TI.md) · [Older benchmark archive](docs/BENCHMARKS_2080TI_22GB.md) · [Third-party notices](notices)
