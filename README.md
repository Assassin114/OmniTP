# OmniTP

**在两张 RTX 2080 Ti 22GB 上，用原生 Windows 双卡张量并行跑 512K 长上下文的本地推理引擎。**

[![Version](https://img.shields.io/badge/version-v0.3.0-blue)](OMNITP.md)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![OS](https://img.shields.io/badge/OS-Windows%20%E5%B7%B2%E5%AE%9E%E6%B5%8B%20%7C%20Linux%20%E6%BA%90%E7%A0%81%E9%80%82%E9%85%8D-informational)](#硬件和平台验证)
[![GPU](https://img.shields.io/badge/GPU-CUDA%20sm__75%20%E5%B7%B2%E5%AE%9E%E6%B5%8B%EF%BC%88sm__80%E2%80%93sm__120%20%E6%BA%90%E7%A0%81%EF%BC%89-76b900)](#硬件和平台验证)

**简体中文** · [English](README_EN.md) · [实测数据](#实测性能双-rtx-2080-ti-22gb) · [快速开始](#快速开始) · [v0.3.0 实测](docs/BENCHMARKS_V030_2080TI.md) · [v0.2.0 实测](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md)

> 当前实测覆盖：Windows 11 · 双 RTX 2080 Ti 22GB（扩容版）。其他平台的状态见[硬件和平台验证](#硬件和平台验证)。

OmniTP 让两张 RTX 2080 Ti 22GB 一起计算模型的每一层。它直读 GGUF，有 NVLink 桥时卡间直传，无桥时走主机锁页内存（HostRing），两种传输都无需 NCCL。

## OmniTP v0.3.0 · Qwen4-35B UD-IQ4_XS

双 RTX 2080 Ti 22GB 走 NVLink，4×8K MTP 预填充较 v0.2.0 提高 **39.98%**，解码下降 **2.26%**。16×4K MTP 解码总吞吐 / 单路均速达到 **603.62 / 37.73 tok/s**。

|路数 × 输入|草稿|预填充 (tok/s)|解码总速 / 单路 (tok/s)|平均 TTFT (ms)|较 v0.2.0 预填充 / 解码|对 llama.cpp 预填充 / 解码|
|---|---|---:|---:|---:|---:|---:|
|1×8K|DFlash2|4263.56|239.36 / 239.36|1930.59|+6.34% / -2.12%|1.61× / 3.25×|
|4×8K|MTP|3134.19|426.33 / 106.58|2612.95|+39.98% / -2.26%|2.23× / 2.63×|
|8×4K|MTP|2981.08|512.17 / 64.02|1373.58|—|—|
|16×4K|MTP|2862.46|603.62 / 37.73|1430.53|—|—|

OmniTP 顺序接入，解码取全重叠窗口。同机 llama.cpp v1.2.0（b13368，CUDA 13.5）同时发出请求、自回归解码，倍数包含这些差异。— 表示缺少对照。桌面活跃与旧版锁屏条件不同，Flash-Next 20 项可比解码变化中位数为 −2.24%。部分 HostRing 和多路输出有差异。[查看 41 项结果、协议及一致性](docs/BENCHMARKS_V030_2080TI.md)。

![Qwen4 MTP 并发解码总速与单路均速](docs/media/omnitp/v030-qwen4-zh.svg)

## v0.2.0 核心升级与实测亮点

Flash-Next 在动态显存池放不下全部专家时自动调整并发预填充分块。双 RTX 2080 Ti 22GB 上，NVLink 顺序接入的 IQ3_XXS 16×4K 预填充比首轮提高 **307.98%**，UD-Q4_K_XL 8×4K 提高 **389.73%**。后者四槽请求 MTP 时，低驻留策略自动跳过草稿加载，净解码提高 **37.40%**。这些是相同命令和输入下的整版变化，输出可能变化。

**默认顺序接入**（Windows，sm_75，第二轮 `8f10fa014`）。表中按行指定草稿方式，其余使用引擎默认策略。单位为词元/秒。多路预填充包含交错解码，净解码只计所有请求同时解码期间的合计速度。

|模型|路数 × 输入|草稿|预填充 NVLink|预填充 HostRing|净解码 NVLink|净解码 HostRing|
|---|---|---|---:|---:|---:|---:|
|Flash-Next Q2_0|1×4K|无草稿|2,554.73|1,887.38|87.59|82.65|
|Flash-Next Q2_0|1×16K|无草稿|2,780.77|2,572.30|86.55|82.20|
|Flash-Next Q2_0|16×4K|MTP|1,869.63|2,076.29|350.87（21.93/路）|306.67（19.17/路）|
|Flash-Next IQ3_XXS|4×4K|MTP|2,024.47|1,801.23|200.96（50.24/路）|186.48（46.62/路）|
|Flash-Next IQ3_XXS|16×4K|MTP|1,888.32|1,633.09|284.74（17.80/路）|253.83（15.86/路）|
|Flash-Next UD-Q4_K_XL|1×4K|MTP|1,120.23|930.17|67.98|63.95|
|Flash-Next UD-Q4_K_XL|4×4K|MTP → 跳过|1,069.94|892.52|110.37（27.59/路）|106.67（26.67/路）|
|Flash-Next UD-Q4_K_XL|8×4K|无草稿|1,029.02|863.11|120.90（15.11/路）|117.60（14.70/路）|
|Qwen4 UD-IQ4_XS|1×8K|DFlash2|4,009.40|3,894.09|244.55|222.76|
|Qwen4 UD-IQ4_XS|1×480K|DFlash2|2,494.29|2,404.58|199.53|184.40|
|Qwen4 UD-IQ4_XS|4×8K|MTP|2,239.02|1,857.70|436.20（109.05/路）|392.96（98.24/路）|

Qwen4 UD-IQ4_XS 用 DFlash2 时，NVLink 单路 8K 和 480K 分别达到 **244.6** 和 **199.5** 词元/秒。**原生预读补测**中，4×256K MTP 用 `prefix64` 实现四路重叠，NVLink 合计 **341.3** 词元/秒（每路 85.33）。该值仅适用于预读协议。

Windows 绿色包自带运行库和服务脚本。[完整报告](docs/BENCHMARKS_V020_2080TI.md)列出首轮 15 项和第二轮 28 项优化、输出差异、回退项目及最终包验证。下方历史图表均为 v0.1.0。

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

第三方信息来自各项目公开文档，核对日期 2026-12-10：llama.cpp 以 `b13101` 为准，其余项目以当日公开主分支文档为准。[sfnx](https://github.com/johnfink8/sfnx) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) · [Strata](https://github.com/Niko1221/Strata/blob/main/docs/MULTI_GPU.md) · [vLLM-2080Ti-Definitive](https://github.com/weicj/vLLM-2080Ti-Definitive)。表中不放速度。llama.cpp 的同机实测见[同机对照](#llama-cpp-compare)；其余项目还没有在同一台机器上跑过，不做估算。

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

安装 Python 3.10+ 和支持 CUDA 13.5 的 NVIDIA 驱动。包内已附 CUDA 与 Visual C++ 运行库，无需克隆仓库，也无需安装 CUDA Toolkit 或 Visual Studio。从源码构建后可在仓库根目录运行 `.\scripts\package_omnitp.ps1 -Version v0.3.0 -OutDir ..\OmniTP-release-packages\v0.3.0` 打包。已有压缩包时，在包所在目录打开 PowerShell。

```powershell
Expand-Archive -LiteralPath .\OmniTP-v0.3.0-win64-sm75-cuda13.5.zip -DestinationPath .\OmniTP-v0.3.0
Set-Location .\OmniTP-v0.3.0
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

在仓库根目录运行 `python tools/render_readme_charts.py`，即可仅凭仓库数据重绘v0.1.0 的 12 张中英文 SVG 和基于 [v0.3.0 矩阵](docs/benchmarks/v030-matrix.csv) 的两张新图。60 项正式实测记录已公开。 [并发矩阵 CSV](docs/benchmarks/v010-conc-matrix.csv)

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

[工程与维护说明](OMNITP.md) · [v0.3.0 实测](docs/BENCHMARKS_V030_2080TI.md) · [v0.2.0 实测](docs/BENCHMARKS_V020_2080TI.md) · [v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md) · [历史实测档案](docs/BENCHMARKS_2080TI_22GB.md) · [第三方声明](notices)
