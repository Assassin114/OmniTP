# OmniTP

**在两张 RTX 2080 Ti 22GB 上，用原生 Windows 双卡张量并行跑 512K 长上下文的本地推理引擎。**

[![Version](https://img.shields.io/badge/version-v0.2.0-blue)](OMNITP.md)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![OS](https://img.shields.io/badge/OS-Windows%20%E5%B7%B2%E5%AE%9E%E6%B5%8B%20%7C%20Linux%20%E6%BA%90%E7%A0%81%E9%80%82%E9%85%8D-informational)](#硬件和平台验证)
[![GPU](https://img.shields.io/badge/GPU-CUDA%20sm__75%20%E5%B7%B2%E5%AE%9E%E6%B5%8B%EF%BC%88sm__80%E2%80%93sm__120%20%E6%BA%90%E7%A0%81%EF%BC%89-76b900)](#硬件和平台验证)

**简体中文** · [English](README_EN.md) · [实测数据](#peak-comparison) · [快速开始](#快速开始) · [v0.2.0 实测](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md)

> 当前实测覆盖：Windows 11 · 双 RTX 2080 Ti 22GB（扩容版）。其他平台的状态见[硬件和平台验证](#硬件和平台验证)。

OmniTP 让两张 RTX 2080 Ti 22GB 一起计算模型的每一层。它直读 GGUF，有 NVLink 桥时卡间直传，无桥时走主机锁页内存（HostRing），两种传输都无需 NCCL。

<a id="peak-comparison"></a>

## OmniTP v0.2.0 · 同机三框架巅峰对比（双 RTX 2080 Ti 22GB）

在 Strata 调优后能满槽的 **14 组**中，OmniTP 解码总速全部领先，为 Strata 峰值的 **1.08×–1.90×**。预填充有 13 组领先（**1.38×–2.75×**）。例外是 **IQ4 1×256K**，OmniTP 为 3346.95 tok/s，Strata 解码峰值配置为 **4076.20 tok/s**，OmniTP 仅为其 **0.82×**。

按各自满槽样本统计，OmniTP 解码总速为 Strata 默认的 **1.31×–4.74×**（12 组）、llama.cpp 的 **2.16×–12.62×**（15 组）。**IQ4 16×4K** 下 Strata 调优后仍从 16 路缩至 14 路，未纳入两列 Strata 倍数。

每格为 **预填充 / 解码总速 / 单路均速**（tok/s）**/ 平均 TTFT**（ms）。末三列为 OmniTP 除以对应引擎的 **预填充 / 解码总速**。DF2 为 DFlash2，AR 为无草稿自回归，2G 表示双组。箭头表示申请与实际槽数，缺测用 —。

![七组代表场景](docs/media/omnitp/v020-framework-compare-zh.svg)

OmniTP v0.2.0（`abaa57cea`，NVLink TP2）与 Strata v0.2.37（PP2，Qwen4 0.1.89 / Flash-Next 0.1.84）顺序接入，可用投机解码。llama.cpp v1.2.0（b13368）同时发出请求、自回归解码。各取解码总速最高的一整次记录，标明实际草稿模式。活跃桌面单次测量，倍数包含接入差异和运行波动。[协议、回退与同草稿附表](docs/BENCHMARKS_V020_2080TI.md) · [CSV](docs/benchmarks/v020-framework-compare.csv)

|工作量|OmniTP 最快|Strata 最快|Strata 默认|llama.cpp|对 Strata 最快|对 Strata 默认|对 llama.cpp|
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

## OmniTP v0.2.0 · 41 项全量实测与关键升级

独立的默认矩阵使用 `81c7b1477`，含 Flash-Next 23 项、Qwen4 18 项。以下为 Qwen4 UD-IQ4_XS MTP，变化**相对早期预研轮次 `8f10fa014`**。本轮桌面活跃，预研时锁屏。Flash-Next 20 项可比解码变化中位数为 -2.24%。部分 HostRing 和多路输出有差异。[完整矩阵与逐词匹配](docs/BENCHMARKS_V020_2080TI.md)

|传输 · 路数 × 输入|预填充 (tok/s)|解码总速 / 单路均速 (tok/s)|平均 TTFT (ms)|预填充 / 解码变化|
|---|---|---|---|---|
|NVLink 4×8K|3134.19|426.33 / 106.58|2612.95|+39.98% / -2.26%|
|NVLink 16×4K|2862.46|603.62 / 37.73|1430.53|— / —|
|HostRing 4×8K|2539.56|387.55 / 96.89|3225.06|+36.70% / -1.38%|
|HostRing 16×4K|2236.11|539.87 / 33.74|1831.29|— / —|

![Qwen4 解码总速与单路均速](docs/media/omnitp/v020-qwen4-zh.svg)

六项优化默认开启，分别设为 `0` 即可回退。

- `FNX_Q8_KV_GUARD` · 为 Q8 的 KV 扩容预留空间
- `FNX_PF_DYN_PASS` · 动态选择预填充分块
- `FNX_Q4_CONC_ADAPT` · 自适应调整 Qwen4 并发接入间隔
- `FNX_Q4_ATTN_SMEM_REUSE` · 复用 Qwen4 注意力共享内存
- `FNX_PF_HR_SPLIT_NK1` · 流水处理 HostRing 单块预填充
- `FNX_PF_HR_SMALL_1HOP` · HostRing 小块单跳传输

## v0.1.0 历史基线

下面是同一台 Windows 11 机器上的 `v0.1.0` 实测，包含 [60/60 条通过的并发矩阵](docs/BENCHMARKS_V010_2080TI.md#concurrency-matrix)和原有长文、同机对照。其中 `4 × 256K` 使用 `--max-new 640` 与 `FNX_KV_EXPAND_RESERVE_MIB=1024` 扩池，其余速度测试每路输出 256 词元。

<table>
<tr>
<td width="50%" valign="top"><h3>381.0 / 325.0 tok/s</h3><b>Qwen4 Q4 · 512K 池 · 4 × 120K（每路 95.2 / 81.2）</b><br>MTP 聚合解码 · 全重叠窗口 0.70 s / 0.84 s（NVLink / HostRing）</td>
<td width="50%" valign="top"><h3>129.4 tok/s</h3><b>Qwen4 Q4 · 512K 池 · 单路 480K</b><br>NVLink + MTP 解码 · 同配置大海捞针命中</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>609.4 / 545.1 tok/s</h3><b>Qwen4 Q4 · 512K 池 · 16 × 8K</b><br>每路 38.09 / 34.07 tok/s<br>MTP 聚合解码 · 稳态全重叠窗口 5.15 s / 5.75 s（NVLink / HostRing）</td>
<td width="50%" valign="top"><h3>517.9 / 471.1 tok/s</h3><b>Qwen4 Q6 · 512K 池 · 16 × 8K</b><br>每路 32.37 / 29.45 tok/s<br>MTP 全重叠聚合解码 · NVLink / HostRing · 100% 路由专家驻显存</td>
</tr>
<tr>
<td width="50%" valign="top"><h3>319.6 / 289.2 tok/s</h3><b>Qwen4 Q4 · 4 × 256K（每路 79.9 / 72.3）</b><br>扩池 114 万+ 槽位 · MTP 聚合解码 · 全重叠窗口 3.52 s / 3.73 s（NVLink / HostRing）</td>
<td width="50%" valign="top"><h3>1.84× / 2.52×</h3><b>Qwen4 Q4 · 同机对照 llama.cpp b13101 layer</b><br>单路 8K 后生成 256 词元 · OmniTP NVLink 无草稿 / MTP</td>
</tr>
</table>

## 为什么做 OmniTP

单看每一项，社区里都有人做过。OmniTP 把这些能力放进了同一个场景：Turing 双卡、原生 Windows、无桥 HostRing、512K 长上下文、GGUF 直读，并给出同机完整实测。

| 能力 | OmniTP | sfnx | ik_llama.cpp | llama.cpp（`-sm tensor`） | 上游 Strata | vLLM-2080Ti-Definitive |
| --- | --- | --- | --- | --- | --- | --- |
| 双卡怎么分工 | 每层张量并行（TP2） | 每层跨卡切分 | `-sm graph` 张量并行 | 张量并行（实验功能） | 分层流水线 | 张量并行（TP2） |
| 卡间通信 | NVLink 核内直写或 HostRing，均不需要 NCCL | 自写 CUDA Graph 环形写入，不需要 NCCL | 双卡不需要 NCCL | 可不启用 NCCL 构建 | 每个验证窗口跨卡一次 | 依赖 NCCL 等通信库 |
| 没有 NVLink 的 GeForce 双卡 | HostRing：禁用 P2P，经主机锁页内存中转，已实测 | 依赖 GPU 间 PCIe P2P 写入 | PCIe P2P；不支持时由 CUDA 经主机内存中转 | PCIe P2P；不支持时由 CUDA 经主机内存中转 | 分层交接流量小，走 PCIe | 公开配置以 NVLink 双卡为主 |
| 运行平台 | 原生 Windows（实测）· Linux（已适配） | Linux（公开实测为 3×V100 PCIe） | Windows / Linux 源码编译 | Windows / Linux / macOS | Windows / Linux / macOS 安装包 | Linux（Docker） |
| Turing（sm_75）专项优化 | INT8 Tensor Core 等专项计算核 | 构建目标不含 sm_75 | 通用 CUDA 路径 | 通用 CUDA 路径 | 通用 CUDA 路径 | SM75 专项补丁 |

第三方信息来自各项目公开文档，核对日期 2026-12-10：llama.cpp 以 `b13101` 为准，其余项目以当日公开主分支文档为准。[sfnx](https://github.com/johnfink8/sfnx) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) · [Strata](https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md) · [vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive)。表中不放速度。Strata v0.2.37 和 llama.cpp v1.2.0 已做[同机实测](#peak-comparison)，其中 llama.cpp 使用分层模式。其他项目未做同机测速。

OmniTP 基于 [Niko1221/Strata](https://github.com/Niko1221/Strata) 与 [johnfink8/sfnx](https://github.com/johnfink8/sfnx) 演化，统一入口命名为 `omnitp.exe`（Linux 为 `omnitp`），自动调度 `engines/` 中的特化核心模块，底层环境变量沿用 `FNX_*` 前缀。

## 实测性能（双 RTX 2080 Ti 22GB）

### 测试平台与口径

作者目前只有下表这一台 Windows 11、128 GiB 内存、双扩容版 RTX 2080 Ti 22GB 的机器，因此全量实测只覆盖这套配置。

| 项目 | 配置 |
| --- | --- |
| 系统 | Windows 11（WDDM） |
| CPU / 内存 | AMD Ryzen 9 5950X · 128 GiB DDR4 |
| 显卡 | 2 × 魔改 RTX 2080 Ti 22GB（`sm_75`，每卡 22,528 MiB，功耗上限 250 W） |
| 互连 | PCIe 3.0 ×8 · NVLink NV2 桥（每卡两条 25.781 GB/s 链路） |
| 两种传输 | NVLink：`-Transport nvlink` 构建，卡间用 NVLink P2P 直写。HostRing：`-Transport hostring` 构建（CMake `OMNITP_NVLINK_P2P=OFF`），禁用 NVLink，走主机锁页内存传输。两者在同一台机器上测试，HostRing 未物理拆桥 |
| 软件 | NVIDIA 驱动 621.14 · CUDA 13.5.37 · OmniTP `v0.1.0` 发布基线 |

全套 60 项并发矩阵与原 5 组实测使用初版 `v0.1.0` 引擎源码；全部实测二进制的 SHA-256 见 [v0.1.0 实测报告](docs/BENCHMARKS_V010_2080TI.md)。

- **传输。** 同机测试 NVLink（`OMNITP_NVLINK_P2P=ON`）和 HostRing（`OMNITP_NVLINK_P2P=OFF`）。HostRing 测试时桥仍在机上，由构建开关禁用 GPU 间 P2P。
- **计时。** 固定的带标签合成文本，各路内容不同。单路取引擎自报的预填充和解码速度，多路预填充为总输入除以全部入场耗时，聚合解码只计全部请求同时解码的窗口。每个用例测一次。
- **口径。** `1K = 1,024 tokens`。矩阵统一用 INT8 KV、MTP（`--spec 4`）、前缀复用 0、KV 暂停 0。图上每路平均和聚合都单独标注。

### Qwen4-35B-A3B 并发实测（512K 池 · 每路 8K → 256）

下列吞吐依次为 NVLink / HostRing。

**Qwen4-35B-A3B · Q4 (UD-IQ4_XS)** — 100% 路由专家常驻显存，16 路聚合解码为 609.4 / 545.1 tok/s，每路 38.09 / 34.07 tok/s。

<p align="center"><img src="docs/media/omnitp/qwen4-q4-conc-zh.svg" alt="Qwen4-35B-A3B · Q4 (UD-IQ4_XS) 的聚合解码和预填充并发对照" width="960"></p>

**Qwen4-35B-A3B · Q6 (UD-Q6_K_XL)** — 100% 路由专家常驻显存且 0 次借位，16 路聚合解码为 517.9 / 471.1 tok/s，每路 32.37 / 29.45 tok/s。

<p align="center"><img src="docs/media/omnitp/qwen4-q6-conc-zh.svg" alt="Qwen4-35B-A3B · Q6 (UD-Q6_K_XL) 的聚合解码和预填充并发对照" width="960"></p>

**Qwen4-35B-A3B · Q8_0** — 86.9%–91.3% 的路由专家驻显存，其余以原 `Q8_0` 格式驻内存，8 路聚合解码达峰，为 398.8 / 360.4 tok/s，每路 49.86 / 45.05 tok/s。

<p align="center"><img src="docs/media/omnitp/qwen4-q8-conc-zh.svg" alt="Qwen4-35B-A3B · Q8_0 的聚合解码和预填充并发对照" width="960"></p>

#### Qwen4 Q4 超长上下文

`UD-IQ4_XS`，MTP（`--spec 4`），单路上下文上限 512K。4 × 256K 使用扩池，每路输出 640 词元。其余用例使用 512K 池，每路输出 256 词元。每格为预填充 / 聚合解码（tok/s）。

| 路数 × 每路输入 | NVLink | HostRing |
| --- | ---: | ---: |
| 1 × 64K | 3,922.7 / 182.7 | 3,450.3 / 167.2 |
| 1 × 256K | 3,073.1 / 146.7 | 未测 |
| 1 × 480K | 2,406.7 / 129.4 | 未测 |
| 4 × 120K | 3,521.5 / 381.0（每路 95.2） | 3,268.8 / 325.0（每路 81.2） |
| 4 × 256K | 3,000.9 / 319.6（每路 79.9） | 2,776.5 / 289.2（每路 72.3） |

4 × 120K 共读入 480K，全重叠窗口为 0.70 s / 0.84 s，每路平均为 95.2 / 81.2 tok/s（NVLink / HostRing）。

4 × 256K 共读入 1,048,576 词元。NVLink / HostRing 的共享 KV 池分别扩到 1,144,704 / 1,170,624 槽位，全重叠窗口为 3.52 s / 3.73 s，每路平均为 79.9 / 72.3 tok/s，初始化 KV 池后每卡剩余 846 / 848 MiB。两种传输的路由专家均 100% 驻显存，KV 暂停均为 0 次。

<a id="llama-cpp-compare"></a>

#### 同机对照：llama.cpp b13101

同一台装有 NVLink 桥的机器，同一份 `UD-IQ4_XS` GGUF。llama.cpp 使用 `b13101`（`882eca0e0`），全部层放进显存，两卡等分（`-ts 1/1`），使用 INT8 KV 和 Flash Attention。

| 测量（tok/s） | llama.cpp（tensor / layer） | OmniTP 无草稿（HostRing / NVLink） | OmniTP MTP（HostRing / NVLink） |
| --- | ---: | ---: | ---: |
| 8K 预填充 | 2,228.2 / 2,981.3 | 3,906.5 / 4,000.2 | 3,819.3 / 4,022.6 |
| 8K 后生成 256 | 75.8 / 78.5 | 134.9 / 144.5 | 168.8 / 198.2 |
| 64K 后生成 256 | 75.2 / 未测 | 未测 | 167.2 / 182.7 |

对比 llama.cpp 较快的 `layer`，OmniTP NVLink 的 8K 后生成速度为无草稿 1.84×、MTP 2.52×。llama-bench 使用随机词元、测三次取平均。OmniTP 使用带标签的固定文本、512K 池、每项测一次。`-sm row` 加载失败。详见 [v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md)。

<a id="needle-480k"></a>

#### 480K 大海捞针

`UD-IQ4_XS`、NVLink、512K 配置、MTP。输入为 491,520 词元的古登堡计划公版书长文，在第 245,760 个词元处（正中间）埋入一句 `Archive record: The confidential launch authorization token is OMNITP-7492-SIGMA.`，文末提问要求只回答这个密钥。预填充 2,411.2 tok/s，请求共 204.05 秒，模型生成 13 个词元后自然停止，原始输出为 `OMNITP-7492-SIGMA<|im_end|>`，密钥完全命中，后面是模型的结束标记。本项只测了 1 次（[v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md)第 5 组）。

### Qwen3.8-Flash-Next 并发实测（128K 池 · 每路 4K → 256）

`v0.1.0` 已跑通以下三种量化的双卡并发，统一加载外置 MTP（`--spec 4`）。16 × 8K 探测未获得全重叠窗口，正式矩阵统一为每路 4K。下列吞吐依次为 NVLink / HostRing。

**Qwen3.8-Flash-Next · Q2_0** — 16 路聚合解码为 348.4 / 305.5 tok/s，每路 21.77 / 19.10 tok/s。

<p align="center"><img src="docs/media/omnitp/flash-next-q2-conc-zh.svg" alt="Qwen3.8-Flash-Next · Q2_0 的聚合解码和预填充并发对照" width="960"></p>

**Qwen3.8-Flash-Next · IQ3_XXS** — 16 路聚合解码为 276.6 / 244.8 tok/s，每路 17.28 / 15.30 tok/s。

<p align="center"><img src="docs/media/omnitp/flash-next-iq3-conc-zh.svg" alt="Qwen3.8-Flash-Next · IQ3_XXS 的聚合解码和预填充并发对照" width="960"></p>

**Qwen3.8-Flash-Next · Q4 (UD-Q4_K_XL)** — 37.8%–40.4% 的路由专家驻双卡显存，其余以原量化从内存按需读回，8 路聚合解码达峰，为 91.8 / 89.5 tok/s，每路 11.48 / 11.19 tok/s。

<p align="center"><img src="docs/media/omnitp/flash-next-q4-conc-zh.svg" alt="Qwen3.8-Flash-Next · Q4 (UD-Q4_K_XL) 的聚合解码和预填充并发对照" width="960"></p>

#### Q2_0 单路 8K 草稿对比

NVLink、64K 池、单路输入 8K、生成 256 词元。

| 草稿 | 预填充 (tok/s) | 解码 (tok/s) |
| --- | ---: | ---: |
| 无（`--spec 0`） | 2,242.3 | 85.6 |
| MTP（`--spec 4`） | 2,055.8 | 126.6 |
| DFlash2（`--spec 6`） | 2,070.9 | 138.2 |

## 快速开始

### 路径 A · Windows 绿色包（双卡 sm_75）

安装 Python 3.10+ 和支持 CUDA 13.5 的 NVIDIA 驱动。包内已附 CUDA 与 Visual C++ 运行库，无需克隆仓库，也无需安装 CUDA Toolkit 或 Visual Studio。从源码构建后可在仓库根目录运行 `.\scripts\package_omnitp.ps1 -Version v0.2.0 -OutDir ..\OmniTP-release-packages\v0.2.0` 打包。已有压缩包时，在包所在目录打开 PowerShell。

```powershell
Expand-Archive -LiteralPath .\OmniTP-v0.2.0-win64-sm75-cuda13.5.zip -DestinationPath .\OmniTP-v0.2.0
Set-Location .\OmniTP-v0.2.0
```

跳过路径 B，在解压目录继续执行下方“下载模型并启动”。包内 `QUICKSTART.txt` 也列出了操作步骤。

### 路径 B · 从源码编译（Windows / Linux）

在仓库根目录准备好 Python 3.10+、CMake 3.25+、Ninja 和 CUDA Toolkit。Windows 使用 Visual Studio 2022 C++ 生成工具，Linux 使用该 CUDA 版本支持的 C++17 编译器。

```powershell
.\scripts\build_omnitp.ps1 -Model q4_35b -Arch 75 -Transport both -Cards 2 -RunTests
```

```bash
MODEL=q4_35b ARCH=75 TRANSPORT=both CARDS=2 RUN_TESTS=1 bash scripts/build_omnitp.sh
```

修改 `Arch` / `ARCH` 和 `Cards` / `CARDS` 可构建其他算力和卡数。构建 Flash-Next 时把模型参数换成 `fnx`。产物位于 `../OmniTP-build/`，包含 `omnitp.exe`（Linux 为 `omnitp`）和 `engines/`。Linux 目前尚无真机验证。

### 下载模型并启动

路径 A 在解压目录执行，路径 B 在仓库根目录执行。Qwen4 Q4 两个分卷约 32 GB。

```sh
python -m pip install -r terminal/requirements.txt huggingface_hub
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir ./models
python scripts/export_tokenizer.py --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out .
```

Windows 路径 A 使用以下命令。路径 B 请把 `.\omnitp.exe` 换成 `../OmniTP-build/omnitp.exe`。

```powershell
.\omnitp.exe --omnitp-dry-run --native models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
python scripts/serve_omnitp.py --config configs/omnitp-win.json --port 8080
```

Linux：

```bash
../OmniTP-build/omnitp --omnitp-dry-run --native models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
python scripts/serve_omnitp.py --config configs/omnitp-linux.json --port 8080
```

另开终端发送首条请求。PowerShell 使用 `curl.exe`，Linux 使用 `curl`。

```powershell
'{"model":"Qwen4-35B-A3B-UD-IQ4_XS","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}' | curl.exe http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' --data-binary '@-'
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-UD-IQ4_XS","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}'
```

### 切换传输、开启 MTP 或运行 Flash-Next

- **传输**：默认检测参与显卡间的双向 P2P。连通且有 NVLink 模块时选 NVLink，其余情况选 HostRing。强制 HostRing 可用 [Windows 模板](configs/omnitp-q4-win-hostring.json) 或 [Linux 模板](configs/omnitp-q4-linux-hostring.json)。也可以设置 `OMNITP_TRANSPORT=hostring`（PowerShell 用 `$env:OMNITP_TRANSPORT = 'hostring'`），或在配置 `args` 里加入 `"--omnitp-transport", "hostring"`。需要指定卡数时用 `OMNITP_CARDS`，默认使用全部可见卡。
- **MTP 和 4 路并发**：先执行下方下载命令。然后在配置 `args` 中加入 `"--mtp", "./models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"`，将 `"--spec", "0"` 改为 `"--spec", "4"`，将 `"--batch", "1"` 改为 `"--batch", "4"`。
- **无草稿并发** 在配置的 `args` 中把 `--batch` 改为 `4`，保留 `--spec 0`。扩池时如需预留显存，加入 `"--kv-expand-reserve-mib", "1024"`。环境变量 `FNX_KV_EXPAND_RESERVE_MIB` 请取消或设为相同值。
- **Qwen4 DFlash2** 自备匹配的草稿权重和配置。在绿色包目录执行 `python scripts/dflash2_pack.py model.safetensors config.json out.pack --q4_0 --q4_0-selector`。将 `"--spec", "0"` 替换成 `"--spec", "6", "--draft", "dflash2", "--draft-model", "./out.pack", "--draft-vocab", "./data/draft_vocab_qwen_64k.bin", "--draft-conf", "0.35"`，不要同时添加 `--mtp`。指定 HostRing 可用上面的传输模板。源码路径分别为 `terminal/tools/dflash2_pack.py` 和 `engine/src/split/data/draft_vocab_qwen_64k.bin`。
- **Flash-Next**：执行下方两条 Flash-Next 命令，再把配置的 `--native` 值换成下方 GGUF、`tokenizer` 改为 `./flash-next/tokenizer`、`model_name` 改为 `Qwen3.8-Flash-Next-Q2_0`，用 `--max-context 65536 --batch 1 --spec 0` 启动。启动器会自动选择 `fnx` 模块；若源码编译时没有构建它，先重复路径 B 的编译并指定 `fnx`。

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir ./models
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "Q2_0/*" --local-dir ./models/flash-next
python scripts/export_tokenizer.py --gguf models/flash-next/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf --out ./flash-next
```

### 复现实测

先关掉服务，让两张卡空闲。把命令里的路径换成你自己的。以下是 Windows 上的三项主推用例。

```powershell
python benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp.exe --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 1 --prompt-len 491520 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --timeout 900 --out results/q4-1x480k.json
python benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp.exe --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 122880 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --timeout 900 --out results/q4-4x120k.json
python benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp.exe --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 262144 --max-new 640 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --env FNX_KV_EXPAND_RESERVE_MIB=1024 --timeout 900 --out results/q4-4x256k-nvlink.json
```

以下是对应的 Linux 命令，尚未在 Linux 真机实测。

```bash
python3 benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 1 --prompt-len 491520 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --timeout 900 --out results/q4-1x480k.json
python3 benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 122880 --max-new 256 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --timeout 900 --out results/q4-4x120k.json
python3 benchmarks/bench_concurrency.py single --exe ../OmniTP-build/omnitp --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mtp models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --batch 4 --prompt-len 262144 --max-new 640 --max-context 524288 --env OMNITP_TRANSPORT=nvlink --env FNX_ARENA=0 --env FNX_CONC_PASS_ROWS=0 --env FNX_CONC_DECODE_STEPS=1 --env FNX_ADMIT_INTERLEAVE=0 --env FNX_KV_EXPAND_RESERVE_MIB=1024 --timeout 900 --out results/q4-4x256k-nvlink.json
```

复现 4 × 256K 的 HostRing 数据时，将 `OMNITP_TRANSPORT` 改为 `hostring`，并换一个输出 JSON 路径。

这个脚本固定使用 INT8 KV 和 `--spec 4`。无草稿用例的引擎参数和 llama-bench 命令见 [v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md)。

运行 `python tools/render_readme_charts.py`，从[历史矩阵](docs/benchmarks/v010-conc-matrix.csv)重绘 12 张历史图，另从[三框架对比](docs/benchmarks/v020-framework-compare.csv)和[默认矩阵](docs/benchmarks/v020-matrix.csv)重绘 4 张中英文图。

## 硬件和平台验证

作者目前只有上述一台 Windows 11、128 GiB 内存、双扩容版 RTX 2080 Ti 22GB 的测试机，全量实测仅覆盖该平台。Linux 构建脚本 `build_omnitp.sh`、配置 `configs/omnitp-*linux*.json` 和基准脚本 `bench_concurrency.py` 已完成代码级修复和静态核查，尚未在 Linux 真机完成适配验证。欢迎使用 Linux、其他显卡或不同内存、显存配置的社区开发者提交实测结果。

| 硬件或平台 | 验证状态 |
| --- | --- |
| 双 RTX 2080 Ti 22GB · Windows 11 WDDM · TP2 · NVLink / HostRing | 已完成真机全量实测，含 HTTP 服务冒烟 |
| NVIDIA `sm_80/86/89/90/120`、Linux、TP3 / TP4 / TP8、AMD HIP | 已适配相应源码和构建路径，支持范围取决于模型尺寸和后端，待社区贡献真机数据 |

提交社区实测时，请附上以下六项：

1. 显卡型号、卡数、每卡显存和互连方式。
2. 操作系统、驱动和 CUDA 或 ROCm 版本。
3. 项目版本或提交、构建参数和传输方式。
4. 模型、量化、草稿配置和 KV 格式。
5. 上下文上限、路数、每路输入和输出词元数。
6. 预填充、聚合生成、每路平均、剩余显存，以及输出哈希或日志。

<a id="how-does-it-work"></a>

<details>
<summary>引擎原理与 16 个环境变量</summary>

- **计算核。** 在 SM75 上，稠密投影按窗口形状选用 INT8 Tensor Core（IMMA）。QSA 稀疏注意力是模型原生结构，引擎在长窗口时用 Tensor Core 计算它，宽窗口时把 Hyper-Connection（HC）分到两张卡。低比特专家直接读取打包权重。
- **通信与调度。** NVLink 在计算核内直写对端显存，HostRing 经锁页内存中转。多路请求共用 CUDA Graph，按实时耗时调节草稿窗口和调度。
- **显存。** 动态专家池可以把冷专家的显存槽位借给 KV，并保护热门专家不被反复换出。MTP 和 DFlash2 草稿层可选。

| 环境变量 | 默认 | 作用 |
| --- | --- | --- |
| `FNX_ARENA` | 1 | 动态专家池：冷专家槽位可借给 KV。设为 0 时关闭借位 |
| `FNX_KV_EXPAND_RESERVE_MIB` | 未设置（关闭） | 在 `FNX_ARENA=0` 下，每张卡预留指定 MiB，再按可用显存自动扩充共享 KV 池 |
| `FNX_EXPERT_RAM_GIB` | Qwen4 为 0 | 留在内存的冷专家预算（GiB）。设为 `off` 且 `FNX_ARENA=0` 时关闭专家缓存 |
| `FNX_Q8S_IMMA_TABLE` | 1 | 按窗口形状选择 SM75 的 INT8 Tensor Core 计算核 |
| `FNX_QSA_TC_DECODE` | 1 | 长窗口时用 Tensor Core 计算 QSA 稀疏注意力 |
| `FNX_HC_TP2_WIDE` | 1 | 宽窗口时把 Hyper-Connection（HC）分到两张卡 |
| `FNX_DF2_TP2_HEAD` | 1 | 双卡并行执行 DFlash2 草稿头 |
| `FNX_EMA_PLANNER` | 1 | 按实时耗时调整草稿窗口与调度 |
| `FNX_TRIM_MTP_KV` | 1 | 未挂载 MTP 草稿层时裁掉 MTP 专用 KV 槽位，含只用 DFlash2 或不用草稿的情况 |
| `FNX_EC_HOT_PROTECT` | 1 | 减少热门专家被换出显存 |
| `FNX_AUTO_RAM_GIB` | 0 | 自动调整专家内存预算，可选更高的显存驻留 |
| `FNX_DF2_DUAL_GPU` | 0 | 多路草稿交替使用两张卡 |
| `FNX_ROLLING_SUFFIX` | 0 | 启用跨请求后缀索引 |
| `FNX_GRAPH_SAMPLE` | 0 | 在 CUDA Graph 内执行采样 |
| `FNX_PINNED_CACHE_MIB` | 0 | 锁页内存缓存容量（MiB） |
| `FNX_CPU_COLD_MOE` | 0 | 允许 CPU 异步计算冷专家 |

</details>

## 路线图与致谢

OmniTP 使用 [MIT 协议](LICENSE)，感谢 [Niko1221/Strata](https://github.com/Niko1221/Strata) 和 [johnfink8/sfnx](https://github.com/johnfink8/sfnx)。

[工程与维护说明](OMNITP.md) · [v0.2.0 实测](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md) · [历史实测档案](docs/BENCHMARKS_2080TI_22GB.md) · [第三方声明](notices)
