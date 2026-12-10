# OmniTP v0.1.0 实测（双 RTX 2080 Ti 22GB，2026-12-10）

同一台机器上的 `v0.1.0` 实测包括原有 5 组基准、60 项并发矩阵以及两项 4 × 256K 扩池实测。扩池实测每路生成 640 词元，其余吞吐测试每路生成 256 词元。服务冒烟和大海捞针按各自配置运行。首页 [README](../README.md) 和 [英文版](../README_EN.md) 的主表与图表都来自这里。更早的数据见[实测档案](BENCHMARKS_2080TI_22GB.md)。

## 一、测试平台与构建

作者目前只有下表这一台 Windows 11、128 GiB 内存、双扩容版 RTX 2080 Ti 22GB 的机器，全量实测只覆盖这套配置。

| 项目 | 配置 |
| --- | --- |
| 系统 | Windows 11，两张卡都在 WDDM 驱动模式 |
| CPU / 内存 | AMD Ryzen 9 5950X · 128 GiB DDR4 |
| 显卡 | 2 × 魔改 GeForce RTX 2080 Ti 22GB（`sm_75`，每卡 22,528 MiB，功耗上限 250 W） |
| 互连 | PCIe 3.0 ×8 · NVLink 每卡两条 25.781 GB/s 链路（引擎自检的卡间写入为 24.7–25.1 GB/s） |
| 驱动与工具链 | NVIDIA 驱动 621.14 · CUDA 13.5（`nvcc` 13.5.37） |
| 源码基线 | 原 5 组基准与 60 项矩阵使用初版 `v0.1.0` 源码。4 × 256K 使用扩池实验构建，刷新后的发布包指纹另列于下文 |
| 两种传输 | NVLink 构建（CMake `OMNITP_NVLINK_P2P=ON`）：卡间用 NVLink P2P 直写。HostRing 构建（`OMNITP_NVLINK_P2P=OFF`）：禁用 NVLink，走主机锁页内存 HostRing 传输，不启用 GPU 间 peer 访问。两者在同一台机器上测试，HostRing 测试时 NVLink 桥仍在机上，未物理拆除 |

| 构建 | 目标 | `strata-split-2.exe` 的 SHA-256 | PE 链接时间（UTC） |
| --- | --- | --- | --- |
| Qwen4 NVLink | `q4_35b-sm75-nvlink` | `7bab81ebe663bff6b3c4d933944e6074565469ba0a5040875871a2cbbca72cd9` | 2026-12-09 13:41:01 |
| Qwen4 HostRing | `q4_35b-sm75-hostring` | `1366c4ad227d9125b2c503d5e47d89350c8c6f13535c92373c8fdfdd5ff664f8` | 2026-12-09 13:41:01 |
| Flash-Next NVLink | `fnx-sm75-nvlink` | `7c8b82dec5dd4318090dfccc2658758f8d7d09c467402dcf8870fca5b7896a99` | 2026-12-09 13:41:03 |
| Flash-Next HostRing | `fnx-sm75-hostring` | `9aed14e89d34e1c27daf054cc062861cecf7a2dca61c6ee8cea4bd3c5a637008` | 2026-12-10 00:33:43 |

前三个构建用于原 5 组与对应并发矩阵实测，`fnx-sm75-hostring` 在同一工具链和相同 `v0.1.0` 引擎源码下补充构建。

## 二、测量口径

- **引擎参数。** `--serve --native <GGUF 首片> --kv int8 --max-context 524288 --lookup 0 --batch <路数> --conversation-cache-mib 0 --ignore-eos`。实测中 Qwen4 Q4 / Q6 / Q8_0 共用同一份外置 MTP 文件 `mtp-Qwen4-35B-A3B-Q8_0.gguf`，通过 `--mtp` 加载并设 `--spec 4`。无草稿用例用 `--spec 0`。Qwen4 Q4 用 `FNX_ARENA=0`，全部 10,240 个路由专家静态驻留显存。Q8_0 使用 512K 动态专家池（`FNX_ARENA=1`、`FNX_ARENA_RESERVE_MIB=2048`、`FNX_EXPERT_RAM_GIB=0` 和专家路由画像）。四路长输入另设 `FNX_CONC_PASS_ROWS=0`、`FNX_CONC_DECODE_STEPS=1`、`FNX_ADMIT_INTERLEAVE=0`。
- **上下文上限。** Flash-Next 第 3 组为 64K（65,536 词元）。后续 60 条并发矩阵中，Flash-Next 的 30 条统一用 128K（131,072 词元）共享池，Qwen4 的 30 条统一用 512K（524,288 词元）共享池。
- **输入。** 固定的带标签合成文本，各路内容不同，所有请求的前缀复用均为 0。`--ignore-eos` 让每路生成到设定上限。4 × 256K 使用 640 词元，其余吞吐测试使用 256 词元。
- **计时。** 单路的预填充和生成取引擎自报时间。所有多路用例的预填充速度均为总输入除以全部入场的墙钟时间。聚合生成速度取最后一路入场至第一路完成之间的全重叠窗口，每路平均为聚合值除以并发数。
- **显存。** 引擎初始化 KV 池时报告的每卡剩余量。
- **次数。** OmniTP 每个用例测 1 次。实测 KV 暂停均为 0。原基准测试结束后两卡回到 93 MiB、0% 占用，没有残留进程。
- **单位。** 速度为 tok/s。`1K = 1,024 tokens`，所以 64K = 65,536、120K = 122,880、256K = 262,144、480K = 491,520。

## 三、第 1 组：Qwen4-35B-A3B · `UD-IQ4_XS` · MTP

| 用例 | 传输 | 预填充 | 聚合生成 | 每路平均 | 草稿接受 | 每卡剩余显存 | 全重叠窗口 | 共享 KV 池槽位 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 × 8K | NVLink | 4,022.6 | 198.2 | 198.2 | 120 / 177（67.8%） | 4,992 MiB | — | — |
| 1 × 8K | HostRing | 3,819.3 | 168.8 | 168.8 | 113 / 192（58.9%） | 5,160 MiB | — | — |
| 1 × 64K | NVLink | 3,922.7 | 182.7 | 182.7 | 115 / 182（63.2%） | 4,992 MiB | — | — |
| 1 × 64K | HostRing | 3,450.3 | 167.2 | 167.2 | 115 / 182（63.2%） | 5,160 MiB | — | — |
| 1 × 256K | NVLink | 3,073.1 | 146.7 | 146.7 | 110 / 184（59.8%） | 4,992 MiB | — | — |
| 1 × 480K | NVLink | 2,406.7 | 129.4 | 129.4 | 139 / 262（53.1%） | 4,992 MiB | — | — |
| 4 × 8K | NVLink | 3,801.4 | 349.3 | 87.3 | 460 / 703（65.4%） | 2,160 MiB | — | — |
| 4 × 8K | HostRing | 3,743.6 | 318.9 | 79.7 | 457 / 696（65.7%） | 2,328 MiB | — | — |
| 4 × 64K | NVLink | 3,764.4 | 390.7 | 97.7 | 438 / 605（72.4%） | 2,160 MiB | — | — |
| 4 × 64K | HostRing | 3,382.6 | 338.8 | 84.7 | 447 / 626（71.4%） | 2,328 MiB | — | — |
| 4 × 120K | NVLink | 3,521.5 | 381.0 | 95.2 | 468 / 629（74.4%） | 2,160 MiB | — | — |
| 4 × 120K | HostRing | 3,268.8 | 325.0 | 81.2 | 471 / 652（72.2%） | 2,328 MiB | — | — |
| 4 × 256K → 640 | NVLink | 3,000.9 | 319.6 | 79.9 | 1,105 / 1,510（73.2%） | 846 MiB | 3.52 s | 1,144,704 |
| 4 × 256K → 640 | HostRing | 2,776.5 | 289.2 | 72.3 | 1,115 / 1,564（71.3%） | 848 MiB | 3.73 s | 1,170,624 |

HostRing 比 NVLink 慢：单路 8K 14.8%，单路 64K 8.5%，4 × 8K 8.7%，4 × 64K 13.3%，4 × 120K 14.7%。原四路用例的完整重叠窗口为 0.70–2.87 秒。

4 × 256K 共读入 1,048,576 词元。`FNX_ARENA=0` 配合 `FNX_KV_EXPAND_RESERVE_MIB=1024`，按两卡中可容纳页数较少的一卡扩充共享池，单路上下文上限保持 524,288 词元。两种传输在相同扩池配置下使用 `--max-new 256` 时，第 0 路在最后一路入场前已生成完毕，全重叠窗口为 0 s。改用 `--max-new 640` 后，两种传输均测得四路全重叠窗口。

两次 640 词元用例的全部 10,240 个路由专家都驻留在显存，`kv_pauses = 0`，首路输出指纹 `slot0_sha16 = 568ae9bb9c9ef2c2`。预填充按总输入除以 JSON 中的 `admit_wall_s`（349.421 / 377.663 s，NVLink / HostRing）计算。

4 × 256K 实验运行所用 Qwen4 模块的 SHA-256 如下。

| 传输 | 实验模块 SHA-256 |
| --- | --- |
| NVLink | `b2dd4e3d4f7e222d6599e0a7e2b693fea2c691f4ae1a3508a37e0b7ab4a56e9a` |
| HostRing | `a770b700db4d9e2a03e6d668b2ee21d2cf9330d9e36314e797ed2f361638ba12` |

## 四、第 2 组：Qwen4-35B-A3B · `Q8_0` · MTP · 512K 动态专家池

| 用例 | 传输 | 预填充 | 聚合生成 | 每路平均 | 草稿接受 | 专家驻显存 | 借位次数 | 每卡剩余显存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 × 8K | NVLink | 3,685.1 | 167.0 | 167.0 | 119 / 178（66.9%） | 86.92% | 0 | 1,958 MiB |
| 1 × 8K | HostRing | 3,496.5 | 154.4 | 154.4 | 119 / 177（67.2%） | 87.94% | 0 | 1,960 MiB |
| 1 × 64K | NVLink | 3,611.3 | 164.0 | 164.0 | 138 / 220（62.7%） | 86.92% | 3 | 1,958 MiB |
| 1 × 64K | HostRing | 3,114.7 | 152.6 | 152.6 | 138 / 223（61.9%） | 87.94% | 3 | 1,960 MiB |
| 4 × 8K | NVLink | 3,574.6 | 324.7 | 81.2 | 435 / 595（73.1%） | 89.04% | 0 | 1,870 MiB |
| 4 × 8K | HostRing | 3,467.2 | 293.7 | 73.4 | 442 / 618（71.5%） | 90.06% | 0 | 1,872 MiB |

专家驻显存为启动时留在显存的路由专家比例，其余冷专家以原 `Q8_0` 格式留在内存，按需读回。借位次数是运行中把冷专家槽借给 KV 的次数。HostRing 比 NVLink 慢：单路 8K 7.6%，单路 64K 6.9%，4 × 8K 9.5%。

## 五、第 3 组：无草稿与三种草稿对比

| 用例 | 草稿 | 预填充 | 生成 | 草稿接受 | 专家驻显存 | 每卡剩余显存 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen4 `UD-IQ4_XS` · NVLink · 1 × 8K | 无（`--spec 0`） | 4,000.2 | 144.5 | — | 100% | 6,034 MiB |
| Qwen4 `UD-IQ4_XS` · HostRing · 1 × 8K | 无（`--spec 0`） | 3,906.5 | 134.9 | — | 100% | 6,200 MiB |
| Qwen4 `UD-IQ4_XS` · 4 × 8K（两种传输） | 无（`--spec 0`） | 启动失败 | — | — | — | — |
| Flash-Next `Q2_0` · NVLink · 1 × 8K | 无（`--spec 0`） | 2,242.3 | 85.6 | — | 90.52% | 404 / 404 MiB |
| Flash-Next `Q2_0` · NVLink · 1 × 8K | MTP（`--spec 4`） | 2,055.8 | 126.6 | 140 / 247（56.7%） | 90.52% | 392 / 392 MiB |
| Flash-Next `Q2_0` · NVLink · 1 × 8K | DFlash2（`--spec 6 --draft-conf 0.35`） | 2,070.9 | 138.2 | 166 / 299（55.5%） | 90.52% | 402 / 834 MiB |

- **启动约束。** 当前构建的 `--spec 0` 只支持单路目标模型解码。`--batch 4 --spec 0` 在就绪前退出，报错为 `sfnx: --spec 0 needs single-request target-only decoding`。多路请使用 MTP（`--spec 4`）。
- **推测解码收益。** Qwen4 NVLink 单路 8K：无草稿 144.5，开 MTP 198.2（+37.1%）。Flash-Next `Q2_0`：MTP +47.9%，DFlash2 +61.4%。

## 六、第 4 组：同机 llama.cpp 对照

- **版本。** GitHub 发布的 `b13101`（程序自报 `1.1.1-dev`，提交 `882eca0e0`），Windows CUDA 13.5 预编译包。两个压缩包都已对照 GitHub 资产核对过 SHA-256。
- **参数。** 同一份 `UD-IQ4_XS` GGUF，全部层放进显存，两卡等份切分，INT8 KV，Flash Attention，连续 3 次取平均：

```text
llama-bench -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -ngl 99 -ctk q8_0 -ctv q8_0 -fa on -sm <tensor|layer|row> -ts 1/1 -p <P> -n <N> -d <D> -r 3 -o json
```

| 测量 | llama.cpp `-sm tensor` | llama.cpp `-sm layer` | OmniTP HostRing 无草稿 | OmniTP NVLink 无草稿 | OmniTP HostRing MTP | OmniTP NVLink MTP |
| --- | --- | --- | --- | --- | --- | --- |
| 8K 预填充（`-p 8192 -n 0`） | 2,228.2 | 2,981.3 | 3,906.5 | 4,000.2 | 3,819.3 | 4,022.6 |
| 8K 上下文后解码 256（`-p 0 -n 256 -d 8192`） | 75.8 | 78.5 | 134.9 | 144.5 | 168.8 | 198.2 |
| 64K 上下文后解码 256（`-p 0 -n 256 -d 65536`） | 75.2 | 未测 | 未测 | 未测 | 167.2 | 182.7 |
| 空上下文解码 256（`-p 0 -n 256 -d 0`） | 83.9 | 80.5 | — | — | — | — |

- **倍率。** 与 llama.cpp 两种模式里较快的 `layer` 比：无草稿预填充为 1.31×（HostRing）/ 1.34×（NVLink）；无草稿解码为 1.72× / 1.84×；开 MTP 解码为 2.15× / 2.52×。与 `tensor` 比：无草稿解码为 1.78× / 1.91×，MTP 为 2.23× / 2.61×；64K 只测了 MTP，为 2.22×（HostRing）/ 2.43×（NVLink）。
- **`-sm row`。** 加载阶段失败，报错 `device CUDA0 does not support split buffers`，没有可用结果。
- **差异要说清楚。** llama-bench 使用随机词元，连续 3 次取平均，没有推测解码。OmniTP 使用固定的带标签文本、512K 上限配置，每项只测 1 次。所以先比无草稿的 `--spec 0`，再单列 MTP 结果。测试期间机器装着 NVLink 桥，llama.cpp 和 OmniTP 跑在同一硬件上。
- **作废记录。** 第一轮 llama.cpp 命令把 `-ts 1/1` 误写成 `-ts 1,1`，程序把它当成两次单值切分。原始记录保留，速度不进入对照。

## 七、第 5 组：真实 HTTP 服务与 480K 大海捞针

### HTTP 冒烟

复现时用 `python scripts/serve_omnitp.py --config <配置文件> --port 8080` 起服务，引擎参数为 `--batch 1 --spec 0`、512K 上限、INT8 KV、`FNX_ARENA=0`。发送一条聊天请求：“What is the capital of France? Reply with only its name.”，`max_tokens` 为 24，temperature 0。

| 传输 | 就绪耗时 | HTTP 状态 | 请求耗时 | 回复 | 干净退出 |
| --- | --- | --- | --- | --- | --- |
| NVLink | 16.56 秒 | 200 | 0.105 秒 | Paris | 是 |
| HostRing | 15.96 秒 | 200 | 0.122 秒 | Paris | 是 |

同样的服务改成 `--batch 4 --spec 0` 时，引擎在就绪前退出，报错与第 3 组相同。首轮还把分词器路径指向了父目录，这条记录保留但不计入验收。

#### 发布候选构建最终验收（2026-12-10）

在同一台双 RTX 2080 Ti 上，使用最终 `v0.1.0` 的构建脚本与 CMake 包装（`scripts/build_omnitp.ps1 -Model q4_35b -Arch 75 -Transport both -Cards 2`）重新编译双传输引擎。NVLink 启用 P2P，HostRing 关闭 P2P。两次构建均成功，`strata-split-2.exe` 的 SHA-256 如下。

| 传输 | SHA-256 |
| --- | --- |
| NVLink | `8c8399b41f60acc63d7942476c051e4d1a7c573a5b5103185fe1b29938f03aa7` |
| HostRing | `386812cd48b4c2e136dc4d67b7cb174f16141ec1f1797c8579d1e2d89feee5be` |

按首页步骤从 `UD-IQ4_XS` 首个 GGUF 分卷导出分词器，核实 `tokenizer/` 含 `vocab.json`、`merges.txt`、`token_type.json`。本机 CUDA 13.5 的共享 DLL 位于 `bin\x64`，启动时将 `bin` 和 `bin\x64` 都加入 `PATH`。

使用两份 Windows 配置模板依次启动服务，沿用 512K 上限、INT8 KV 和 `FNX_ARENA=0`。四路配置基于 NVLink 模板，使用外置 `mtp-Qwen4-35B-A3B-Q8_0.gguf`，由四个线程同时向 `/v1/chat/completions` 发送请求。各请求的 `temperature` 为 0，`max_tokens` 为 24。就绪耗时从启动计至 `/health` 返回 HTTP 200，请求耗时由客户端测量。

| 配置 | 就绪耗时 | HTTP 200 | 回复和单请求耗时 | 干净退出 |
| --- | ---: | ---: | --- | --- |
| NVLink，`--batch 1 --spec 0` | 16.64 秒 | 1/1 | Paris 0.215 秒 | 是 |
| HostRing，`--batch 1 --spec 0` | 17.15 秒 | 1/1 | Paris 0.241 秒 | 是 |
| NVLink + MTP，`--batch 4 --spec 4` | 18.24 秒 | 4/4 | 法国 Paris 0.659 秒，日本 Tokyo 0.694 秒，意大利 Rome 0.545 秒，德国 Berlin 0.591 秒 | 是 |

三轮服务均以退出码 0 停止，8080 端口释放，服务和引擎子进程均已退出。最终两张 GPU 均为 87 MiB 显存占用和 0% 利用率。

#### OmniTP 命名统一后复验（2026-12-10）

使用双 RTX 2080 Ti 和 CUDA 13.5 重新编译 Qwen4-35B-A3B 的 NVLink 与 HostRing 版本。可执行文件统一命名为 `omnitp-tp2.exe`，CUDA 核函数零改动。上文 60 项并发实测及其二进制记录仍对应当时的构建。

| 传输 | `omnitp-tp2.exe` 的 SHA-256 | CTest |
| --- | --- | --- |
| NVLink | `73f986f5cfeb78b8d9661755f6bfbcc8f142101a4d22911c05cba85a8f509738` | 24 通过，0 失败 |
| HostRing | `9ef73752c18f444f98217a230efdba076107fa2a40a07ab010e825ca4b467cb9` | 23 通过，0 失败，1 跳过 |

HostRing 按既有测试条件跳过 `hc_tp2_golden`，该用例验证 NVLink 的 TP2 HC 路径。

从 `UD-IQ4_XS` 首片运行 `scripts/export_tokenizer.py`，确认生成 `vocab.json`、`merges.txt`、`token_type.json`。三轮均通过 `scripts/serve_omnitp.py` 在 8080 端口启动，外部 `PATH` 不含 CUDA DLL 目录，由入口从 `CUDA_PATH` 自动补齐。继续使用 512K 上限、INT8 KV 和 `FNX_ARENA=0`，四路 MTP 由四个客户端线程同时发出请求。

| 配置 | 就绪耗时 | HTTP 200 | 回复与请求耗时 |
| --- | ---: | ---: | --- |
| NVLink，`--batch 1 --spec 0` | 18.403 秒 | 1/1 | Paris 0.121 秒 |
| HostRing，`--batch 1 --spec 0` | 16.977 秒 | 1/1 | Paris 0.140 秒 |
| NVLink + MTP，`--batch 4 --spec 4` | 18.198 秒 | 4/4 | Paris 0.156 秒，Tokyo 0.541 秒，Rome 0.399 秒，Berlin 0.563 秒 |

合计 6/6 请求返回 HTTP 200。三轮的服务退出码均为 0，8080 端口和引擎进程均已释放。每轮结束后两张 GPU 均恢复到 87 MiB 显存占用和 0% 利用率。

#### v0.1.0 初版绿色包与统一入口验收（2026-12-10）

在同一台 Windows 11 双 RTX 2080 Ti 22GB（`sm_75`、NVLink NV2、驱动 621.14、CUDA 13.5.37）机器上，重新构建 Qwen4 和 Flash-Next 的 NVLink、HostRing 共四个模块。两套 NVLink 的 CTest 各通过 25 项，两套 HostRing 各通过 24 项并按预期跳过 `hc_tp2_golden`。启动器纯 CPU 构建的单测单独通过。

绿色包为 `OmniTP-v0.1.0-win64-sm75-cuda13.5.zip`，483,480,956 字节，共 19 个文件。核对了包外 ZIP 的 SHA-256 与包内逐文件清单。包内的 `omnitp.exe` 为 354,304 字节，PE 仅静态导入 `KERNEL32.dll`。

将包解压到干净目录，移除 `CUDA_PATH` 和 `PATH` 里的外部 CUDA 目录后，从包内配置启动服务。三个 dry-run 的标准输出均为空，路由依次为 Qwen4 自动选 NVLink、Qwen4 强制 HostRing、Flash-Next 自动选 NVLink。四次服务运行都从包内 `runtime/` 加载 `cublas64_13.dll` 和 `cublasLt64_13.dll`。

| 模型 | 传输 | 引擎参数 | HTTP 200 | 回复 |
| --- | --- | --- | ---: | --- |
| Qwen4 Q4 | 自动 NVLink | `--batch 1 --spec 0` | 1/1 | Paris |
| Qwen4 Q4 | `OMNITP_TRANSPORT=hostring` | `--batch 1 --spec 0` | 1/1 | Paris |
| Qwen4 Q4 | 自动 NVLink | `--batch 4 --spec 4`，外置 MTP | 4/4 | Paris、Tokyo、Rome、Berlin |
| Flash-Next Q2_0 | 自动 NVLink | `--batch 1 --spec 0` | 1/1 | Paris |

四次停服退出码均为 0，未发现残留启动器或特化进程。另将包内启动器强制结束一次，Windows Job 清理了正在运行的特化进程。每次清理后两张卡均为 87 MiB、0% GPU 利用率。


#### v0.1.0 扩池版绿色包复验

使用 CUDA 13.5.37 全量重编启动器和四个模块。Qwen4 的 NVLink 通过 25 项 CTest，HostRing 通过 25 项，两套均无失败。

从新解压目录以 `FNX_ARENA=0` 和 `FNX_KV_EXPAND_RESERVE_MIB=1024` 启动 NVLink 模块，单路上下文上限为 524,288 词元。四路各输入 1,024 词元、各生成 16 词元，日志显示扩到 1,144,704 个共享 KV 槽位。客户端发送 `QUIT` 后启动器退出码为 0。该变量默认未设置，沿用初版的固定池分配。关闭扩池的对照也完成了同样的四路请求，退出码为 0，生成的 64 个词元与初版绿色包逐路一致。

刷新后的 `OmniTP-v0.1.0-win64-sm75-cuda13.5.zip` 为 483,482,014 字节，内含 19 个文件。包外 ZIP 哈希和包内 18 项逐文件哈希均已核对。

| 文件 | SHA-256 |
| --- | --- |
| `OmniTP-v0.1.0-win64-sm75-cuda13.5.zip` | `2fd1917783d1ff7f997d5bef2b0c736e4653f14b7bef220af8dc4d6104146522` |
| `omnitp.exe` | `ad8685688ec5200384b8b482789eb36f92f52303d4c1a28b2b0f20226df36a59` |
| `engines/omnitp-q4_35b-sm75-tp2-nvlink.exe` | `63dd623d98d3204018ed078eef06f47c685ccb2f8e87fe8c5046f4c101d71502` |
| `engines/omnitp-q4_35b-sm75-tp2-hostring.exe` | `0198bfff588104a4305f4ef99db8ff4b857aef25712a8ca3074c357bd5e13490` |
| `engines/omnitp-fnx-sm75-tp2-nvlink.exe` | `88f421a5ce6dfd6ff1c1db12d8681cd21204929d9912b3f4bd930a0c3ef2665e` |
| `engines/omnitp-fnx-sm75-tp2-hostring.exe` | `a34cab0a93605fdde30a0c9b242441dc81bf050af05926b1d60db5a9d46121ff` |

### 480K 大海捞针

- **输入。** 491,520 词元的长文，取自古登堡计划的公版书（编号 1260、1342、1399、1661、2600）。在第 245,760 个词元处（正中间）插入一句：`Archive record: The confidential launch authorization token is OMNITP-7492-SIGMA.`。文末套聊天模板提问：“What is the confidential launch authorization token? Reply with the exact token only.”
- **配置。** Qwen4 `UD-IQ4_XS`，NVLink，512K 上限，`--batch 1 --mtp ... --spec 4`，`FNX_ARENA=0`，生成上限 64 词元，不加 `--ignore-eos`。
- **结果。** 预填充 2,411.2 tok/s（203.85 秒），生成 13 个词元后自然停止，请求共 204.05 秒。原始输出为 `OMNITP-7492-SIGMA<|im_end|>`：密钥完全命中，后面跟的是模型的结束标记。本项只测了 1 次。

## 八、输出一致性

每个用例记录首路输出的 SHA-256 前 16 位。

- **开不开 MTP 输出相同。** Qwen4 单路 8K：NVLink 下无草稿和 MTP 都是 `d2984e42c53697b9`，HostRing 下都是 `6438766bb05de17c`。
- **两种传输输出相同的用例。** Qwen4 的 4 路用例，以及全部 Q8_0 用例：NVLink 与 HostRing 首路输出一致（如 4 × 120K 均为 `b8a9af28f73fe0fe`，Q8_0 8K 均为 `ee93ba7c44369304`）。Q8_0 的单路与 4 路首路输出也一致。
- **两种传输输出不同的用例。** Qwen4 单路的 NVLink 与 HostRing 指纹不同（8K：`d2984e42c53697b9` 对 `6438766bb05de17c`）。HostRing 单路和它的 4 路首路一致。

## 九、可复现附录

### llama-bench 原始输出摘录

以 `g4-llama-tensor-p0-n256-d8192-dual`（`-sm tensor`、8K 上下文后解码 256）为例，`llama-bench -o json` 的关键字段如下。程序自报的版本号与 GitHub 发布 `b13101` 一致。KV 为 `q8_0`、Flash Attention 开启、两卡等份切分、全部层放进显存，这些都在输出里记录：

```json
{
  "build_commit": "882eca0e0",
  "build_number": 13101,
  "gpu_info": "NVIDIA GeForce RTX 2080 Ti, NVIDIA GeForce RTX 2080 Ti",
  "model_type": "qwen4exp 35B.A3B IQ4_XS - 4.25 bpw",
  "type_k": "q8_0",
  "type_v": "q8_0",
  "n_gpu_layers": 99,
  "split_mode": "tensor",
  "tensor_split": "1.00/1.00",
  "flash_attn": 1,
  "no_kv_offload": false,
  "n_prompt": 0,
  "n_gen": 256,
  "n_depth": 8192,
  "avg_ts": 75.801205,
  "stddev_ts": 2.418338,
  "samples_ts": [73.0355, 76.8504, 77.5177]
}
```

### OmniTP 引擎命令（路径已替换为占位）

以下为各组直接启动引擎时使用的参数，`<…>` 换成你的文件路径。

```text
# Qwen4 Q4 单路，无草稿（第 3 组）
FNX_ARENA=0
omnitp --omnitp-transport nvlink --serve --native <UD-IQ4_XS 首片> --kv int8 --max-context 524288 --ignore-eos --spec 0 --lookup 0 --batch 1 --conversation-cache-mib 0

# Qwen4 Q4 单路，MTP（第 1 组）
FNX_ARENA=0
omnitp --omnitp-transport nvlink --serve --native <UD-IQ4_XS 首片> --kv int8 --max-context 524288 --ignore-eos --spec 4 --lookup 0 --batch 1 --mtp <mtp-Qwen4-35B-A3B-Q8_0.gguf> --conversation-cache-mib 0

# Qwen4 Q4 四路，MTP（第 1 组）
FNX_ARENA=0 FNX_CONC_PASS_ROWS=0 FNX_CONC_DECODE_STEPS=1 FNX_ADMIT_INTERLEAVE=0
omnitp --omnitp-transport nvlink --serve --native <UD-IQ4_XS 首片> --kv int8 --max-context 524288 --ignore-eos --spec 4 --lookup 0 --batch 4 --mtp <mtp-Qwen4-35B-A3B-Q8_0.gguf> --conversation-cache-mib 0

# Flash-Next Q2_0 单路，DFlash2（第 3 组）
omnitp --omnitp-transport nvlink --serve --native <Qwen3.8-Flash-Next Q2_0 首片> --kv int8 --max-context 65536 --ignore-eos --spec 6 --lookup 0 --batch 1 --conversation-cache-mib 0 --draft dflash2 --draft-model <qwen3.8-flash-next-dflash2.q4_0-selq4.pack> --draft-vocab <draft_vocab.bin> --draft-conf 0.35

# 480K 大海捞针（第 5 组，不加 --ignore-eos）
FNX_ARENA=0
omnitp --omnitp-transport nvlink --serve --native <UD-IQ4_XS 首片> --kv int8 --max-context 524288 --spec 4 --lookup 0 --batch 1 --mtp <mtp-Qwen4-35B-A3B-Q8_0.gguf> --conversation-cache-mib 0
```

Q8_0 用例与 Q4 MTP 用例参数相同，只是换成 `Q8_0` 首片，环境变量改为动态专家池：`FNX_ARENA=1 FNX_ARENA_RESERVE_MIB=2048 FNX_EXPERT_RAM_GIB=0 FNX_EXPERT_PROFILE=<qwen4_35b_expert_routes.bin>`。四路再加上面三个 `FNX_CONC_*` / `FNX_ADMIT_*` 变量。HostRing 用例换成 HostRing 构建的可执行文件。

### 4 × 120K 的每路耗时与总时长

四路请求依次入场，最后一路入场后进入全重叠解码窗口。表中第 0 至第 3 路的耗时取自引擎的 `BDONE`，即脚本记录的 `slots[i]["ms"]`。每路从预填充结束后、生成首个词元前开始计时，到该路生成完 256 词元为止。早入场的请求在此期间还会等候后续请求预填充，这些等待也计入该路耗时。

| 项目 | NVLink | HostRing |
| --- | --- | --- |
| 第 0 路 | 105,962.7 ms | 114,205.4 ms |
| 第 1 路 | 71,638.2 ms | 77,186.1 ms |
| 第 2 路 | 37,031.8 ms | 39,941.9 ms |
| 第 3 路 | 2,239.6 ms | 2,501.7 ms |
| 四路全部入场耗时 | 139.58 s | 150.37 s |
| 全重叠解码窗口 | 0.696 s | 0.840 s |
| 从首个请求到全部完成 | 141.81 s | 152.86 s |
| 含引擎启动的总耗时 | 162.77 s | 174.39 s |
| 端到端聚合（含预填充） | 7.22 tok/s | 6.70 tok/s |

首页的 381.0 / 325.0 tok/s 是全重叠解码窗口内的聚合解码速度。四路共读入 491,520 个提示词词元，预填充时间占了绝大部分，所以计入预填充的端到端聚合只有 7.22 / 6.70 tok/s。

## 十、原始数据

原始命令、引擎日志、每个用例的 JSON、GPU 采样和 `summary.csv` 保存在测试机的结果目录 `v010-repro-20261210/` 中。用例名形如 `g1-UD-IQ4_XS-NVLink-b4-p122880-mtp-n256`，依次是组号、量化、传输、路数、每路输入、草稿、生成长度。

<a id="concurrency-matrix"></a>

## 十一、6 组并发全矩阵

六种模型与量化组合均覆盖 **1 / 2 / 4 / 8 / 16 路**，每档分别使用 NVLink 和 HostRing，共 **60/60 条正式实测通过**。其中 52 条为本轮测量，另 8 条为第 1、2 组中的 Qwen4 Q4 和 Q8_0 各自的单路和四路同构建实测。

- **固定工况。** Qwen4 使用 512K 池，每路 8K 输入。Flash-Next 使用 128K 池，每路 4K 输入。全矩阵均为 INT8 KV、每路输出 256 词元、前缀复用 0、KV 暂停 0。
- **Flash-Next 探测。** `Q2_0` 在 NVLink 下测试 16 × 8K、160K 池时，首路在最后一路入场前已完成，实际全重叠窗口为 0.000 秒。三种量化的正式矩阵统一使用每路 4K、128K 池。三组 GGUF 分片均无内置草稿张量，统一加载外置 MTP（`--mtp <外置 MTP 路径> --spec 4`）。
- **计时与驻留。** 单路取引擎自报时间。多路预填充为总输入除以全部请求的入场耗时，生成取全部请求同时解码的窗口。两个剩余显存值依次为 GPU 0 和 GPU 1，驻留率与剩余显存取自启动日志。借位次数包含预热及正式请求期间的动态池扩容。表中「—」表示单路无需全重叠窗口，或静态池无借位计数。
- **复现参数。** 沿用第二节的引擎参数，以本节的上下文池和并发替换 `--max-context` 与 `--batch`。Qwen4 Q4 / Q6 / Q8_0 共用外置 MTP 文件 `mtp-Qwen4-35B-A3B-Q8_0.gguf`。Q4 使用 `FNX_ARENA=0`，Q6 和 Q8_0 使用第二节的动态池配置与路由画像。Flash-Next Q4 用 `FNX_EXPERT_RAM_GIB=0` 交给引擎安排专家驻留。新测多路设 `FNX_CONC_PASS_ROWS=0 FNX_CONC_DECODE_STEPS=1 FNX_ADMIT_INTERLEAVE=0`。

表中保留两位小数的每路平均。首页图表从汇总数据的聚合值直接除以并发数，再一次舍入到一位小数。

### Qwen4-35B-A3B · `Q4 (UD-IQ4_XS)`

| 并发 | 传输 | 预填充 (tok/s) | 聚合生成 (tok/s) | 每路平均 (tok/s) | 路由专家驻显存 | 剩余显存 GPU 0 / GPU 1 (MiB) | 全重叠窗口 (秒) | 借位次数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | NVLink | 4,022.59 | 198.19 | 198.19 | 100.00% | 4,992 / 4,992 | — | — |
| 1 | HostRing | 3,819.29 | 168.83 | 168.83 | 100.00% | 5,160 / 5,160 | — | — |
| 2 | NVLink | 3,952.71 | 286.79 | 143.40 | 100.00% | 2,230 / 2,230 | 1.719 | — |
| 2 | HostRing | 3,835.21 | 257.51 | 128.76 | 100.00% | 2,398 / 2,398 | 1.914 | — |
| 4 | NVLink | 3,801.39 | 349.28 | 87.32 | 100.00% | 2,160 / 2,160 | 2.614 | — |
| 4 | HostRing | 3,743.63 | 318.88 | 79.72 | 100.00% | 2,328 / 2,328 | 2.869 | — |
| 8 | NVLink | 3,863.24 | 512.90 | 64.11 | 100.00% | 2,024 / 2,024 | 3.433 | — |
| 8 | HostRing | 3,744.06 | 459.01 | 57.38 | 100.00% | 2,192 / 2,192 | 3.836 | — |
| 16 | NVLink | 3,791.39 | 609.42 | 38.09 | 100.00% | 1,754 / 1,754 | 5.148 | — |
| 16 | HostRing | 3,689.99 | 545.14 | 34.07 | 100.00% | 1,922 / 1,922 | 5.754 | — |

### Qwen4-35B-A3B · `Q6 (UD-Q6_K_XL)`

| 并发 | 传输 | 预填充 (tok/s) | 聚合生成 (tok/s) | 每路平均 (tok/s) | 路由专家驻显存 | 剩余显存 GPU 0 / GPU 1 (MiB) | 全重叠窗口 (秒) | 借位次数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | NVLink | 3,739.44 | 182.90 | 182.90 | 100.00% | 1,958 / 1,958 | — | 0 |
| 1 | HostRing | 3,644.61 | 166.50 | 166.50 | 100.00% | 1,960 / 1,960 | — | 0 |
| 2 | NVLink | 3,637.66 | 271.50 | 135.75 | 100.00% | 1,886 / 1,886 | 1.849 | 0 |
| 2 | HostRing | 3,579.64 | 248.42 | 124.21 | 100.00% | 1,888 / 1,888 | 2.021 | 0 |
| 4 | NVLink | 3,619.17 | 369.58 | 92.39 | 100.00% | 1,870 / 1,870 | 2.614 | 0 |
| 4 | HostRing | 3,534.46 | 323.08 | 80.77 | 100.00% | 1,872 / 1,872 | 2.894 | 0 |
| 8 | NVLink | 3,580.03 | 438.25 | 54.78 | 100.00% | 1,870 / 1,870 | 4.091 | 0 |
| 8 | HostRing | 3,502.91 | 399.11 | 49.89 | 100.00% | 1,870 / 1,870 | 4.492 | 0 |
| 16 | NVLink | 3,527.23 | 517.89 | 32.37 | 100.00% | 1,876 / 1,876 | 6.181 | 0 |
| 16 | HostRing | 3,456.81 | 471.13 | 29.45 | 100.00% | 1,876 / 1,876 | 6.794 | 0 |

### Qwen4-35B-A3B · `Q8_0`

| 并发 | 传输 | 预填充 (tok/s) | 聚合生成 (tok/s) | 每路平均 (tok/s) | 路由专家驻显存 | 剩余显存 GPU 0 / GPU 1 (MiB) | 全重叠窗口 (秒) | 借位次数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | NVLink | 3,685.11 | 167.03 | 167.03 | 86.92% | 1,958 / 1,958 | — | 0 |
| 1 | HostRing | 3,496.52 | 154.37 | 154.37 | 87.94% | 1,960 / 1,960 | — | 0 |
| 2 | NVLink | 3,664.50 | 250.33 | 125.16 | 89.46% | 1,882 / 1,882 | 1.925 | 0 |
| 2 | HostRing | 3,495.63 | 227.64 | 113.82 | 90.48% | 1,884 / 1,884 | 2.117 | 0 |
| 4 | NVLink | 3,574.56 | 324.69 | 81.17 | 89.04% | 1,870 / 1,870 | 2.892 | 0 |
| 4 | HostRing | 3,467.15 | 293.71 | 73.43 | 90.06% | 1,872 / 1,872 | 3.091 | 0 |
| 8 | NVLink | 3,304.39 | 398.84 | 49.86 | 91.25% | 1,874 / 1,874 | 3.994 | 3 |
| 8 | HostRing | 3,411.02 | 360.41 | 45.05 | 89.22% | 1,874 / 1,874 | 4.975 | 3 |
| 16 | NVLink | 3,209.32 | 343.55 | 21.47 | 89.57% | 1,874 / 1,874 | 7.408 | 8 |
| 16 | HostRing | 2,495.18 | 322.31 | 20.14 | 90.10% | 1,874 / 1,874 | 7.896 | 8 |

### Qwen3.8-Flash-Next · `Q2_0`

| 并发 | 传输 | 预填充 (tok/s) | 聚合生成 (tok/s) | 每路平均 (tok/s) | 路由专家驻显存 | 剩余显存 GPU 0 / GPU 1 (MiB) | 全重叠窗口 (秒) | 借位次数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | NVLink | 2,020.62 | 127.68 | 127.68 | 90.52% | 394 / 394 | — | 0 |
| 1 | HostRing | 1,973.69 | 117.40 | 117.40 | 90.52% | 392 / 392 | — | 0 |
| 2 | NVLink | 2,000.00 | 185.91 | 92.96 | 90.52% | 302 / 302 | 2.668 | 0 |
| 2 | HostRing | 1,923.46 | 171.70 | 85.85 | 90.52% | 300 / 300 | 2.883 | 0 |
| 4 | NVLink | 1,962.16 | 245.60 | 61.40 | 90.52% | 298 / 298 | 3.693 | 1 |
| 4 | HostRing | 1,897.61 | 220.22 | 55.05 | 90.52% | 296 / 296 | 4.255 | 0 |
| 8 | NVLink | 1,946.42 | 288.00 | 36.00 | 90.52% | 290 / 290 | 6.285 | 2 |
| 8 | HostRing | 1,877.93 | 263.11 | 32.89 | 90.52% | 288 / 288 | 6.879 | 1 |
| 16 | NVLink | 1,184.61 | 348.38 | 21.77 | 88.79% | 274 / 274 | 4.504 | 4 |
| 16 | HostRing | 903.47 | 305.53 | 19.10 | 90.52% | 274 / 274 | 5.135 | 6 |

### Qwen3.8-Flash-Next · `IQ3_XXS`

| 并发 | 传输 | 预填充 (tok/s) | 聚合生成 (tok/s) | 每路平均 (tok/s) | 路由专家驻显存 | 剩余显存 GPU 0 / GPU 1 (MiB) | 全重叠窗口 (秒) | 借位次数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | NVLink | 1,040.49 | 108.00 | 108.00 | 74.46% | 392 / 392 | — | 0 |
| 1 | HostRing | 692.95 | 103.27 | 103.27 | 74.64% | 392 / 392 | — | 0 |
| 2 | NVLink | 997.69 | 151.36 | 75.68 | 74.19% | 300 / 300 | 3.204 | 0 |
| 2 | HostRing | 671.64 | 143.63 | 71.82 | 74.34% | 300 / 300 | 3.077 | 0 |
| 4 | NVLink | 953.50 | 181.69 | 45.42 | 73.60% | 296 / 296 | 4.194 | 0 |
| 4 | HostRing | 650.34 | 181.77 | 45.44 | 73.77% | 296 / 296 | 3.999 | 0 |
| 8 | NVLink | 917.18 | 234.25 | 29.28 | 72.36% | 288 / 288 | 4.717 | 2 |
| 8 | HostRing | 627.41 | 216.76 | 27.10 | 72.54% | 288 / 288 | 5.098 | 2 |
| 16 | NVLink | 847.42 | 276.55 | 17.28 | 69.95% | 272 / 272 | 3.822 | 5 |
| 16 | HostRing | 584.47 | 244.82 | 15.30 | 70.14% | 272 / 272 | 4.318 | 5 |

本轮单次实测中，`IQ3_XXS` 的 HostRing 预填充比 NVLink 低约 31%–33%，高于 `Q2_0` 在 1–8 路的 2%–4% 和 16 路的 23.7%。在约 74% 的专家驻留率下，冷专家从主机内存读回与 HostRing 锁页内存传输争用带宽可能是主因，具体成因留待 `v0.2.0` 剖析复测。

### Qwen3.8-Flash-Next · `Q4 (UD-Q4_K_XL)`

| 并发 | 传输 | 预填充 (tok/s) | 聚合生成 (tok/s) | 每路平均 (tok/s) | 路由专家驻显存 | 剩余显存 GPU 0 / GPU 1 (MiB) | 全重叠窗口 (秒) | 借位次数 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | NVLink | 237.90 | 58.84 | 58.84 | 40.27% | 392 / 392 | — | 0 |
| 1 | HostRing | 212.67 | 55.79 | 55.79 | 40.36% | 394 / 394 | — | 0 |
| 2 | NVLink | 233.77 | 72.58 | 36.29 | 40.10% | 298 / 298 | 6.489 | 0 |
| 2 | HostRing | 209.66 | 70.24 | 35.12 | 40.20% | 300 / 300 | 6.520 | 0 |
| 4 | NVLink | 228.90 | 82.78 | 20.70 | 39.78% | 296 / 296 | 9.036 | 0 |
| 4 | HostRing | 204.83 | 80.52 | 20.13 | 39.87% | 298 / 298 | 9.252 | 0 |
| 8 | NVLink | 223.20 | 91.82 | 11.48 | 39.13% | 288 / 288 | 12.905 | 1 |
| 8 | HostRing | 200.52 | 89.52 | 11.19 | 39.22% | 290 / 290 | 14.310 | 1 |
| 16 | NVLink | 208.69 | 76.68 | 4.79 | 37.83% | 272 / 272 | 15.871 | 5 |
| 16 | HostRing | 188.96 | 77.53 | 4.85 | 37.92% | 274 / 274 | 18.794 | 5 |

Flash-Next Q4 正式用例采样到的最低可用系统内存为 **14.04 GiB**。

矩阵的 `summary.md`、`summary.csv`、构建记录和逐用例原始数据保存在测试结果目录 `v010-conc-matrix-20261210/`。各用例的 `command.json` 记录实际参数，`result.json` 记录逐路结果。仓库公开了全部 60 项正式配置的脱敏数据。在仓库根目录运行 `python tools/render_readme_charts.py` 即可重绘全部 12 张中英文 SVG。 [并发矩阵 CSV](benchmarks/v010-conc-matrix.csv)
