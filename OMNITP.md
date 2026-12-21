# OmniTP 工程与维护说明

**OmniTP v0.3.0** 让两张 RTX 2080 Ti 22GB 用原生 Windows 双卡张量并行跑 512K 长上下文，面向个人长文和本地多智能体。它直读 GGUF，不依赖 NCCL，有 NVLink 时卡间直传，没有时走 HostRing。构建、启动和完整实测见[简体中文手册](README.md)与[英文手册](README_EN.md)。

## 名称与沿革

OmniTP 基于 Strata 与 sfnx 演化。用户统一调用 `omnitp.exe`（Linux 为 `omnitp`），HTTP 服务通过同一个入口加载引擎。底层环境变量沿用 `FNX_*` 前缀。 [Strata](https://github.com/Niko1221/Strata) · [sfnx](https://github.com/johnfink8/sfnx) · [HTTP 服务入口](scripts/serve_omnitp.py)

## v0.3.0 实测

[v0.3.0 实测](docs/BENCHMARKS_V030_2080TI.md)覆盖 41 项。双 RTX 2080 Ti 22GB、NVLink，Qwen4 UD-IQ4_XS 4×8K MTP 预填充 3134.19 tok/s，解码总速 / 单路 426.33 / 106.58 tok/s，平均 TTFT 2612.95 ms。较 v0.2.0 预填充 +39.98%，解码 -2.26%。相对同机 llama.cpp v1.2.0（b13368）预填充 / 解码为 2.23× / 2.63×。引用时注明顺序接入与同时发出、投机与自回归的差异。

## v0.2.0 新增实测

[实测报告](docs/BENCHMARKS_V020_2080TI.md)的 A 至 E 节记录第二轮矩阵 `8f10fa014`。B 为默认顺序接入，C 为原生预读补测，百万输入全重叠须注明 `prefix64`。D 为任务样本，E 为显式调优及输出差异。F 节先列 O-01 至 O-15，再列 Flash-Next 的解码与草稿（F-01 至 F-14）、预填充与稠密压缩（F-15 至 F-24）、暂存与分流（F-25 至 F-28）。开关见[设置表](docs/SETTINGS.md)。

发布时按 G 节区分矩阵构建和加固后的交付构建。复核入口和四个引擎指纹、HostRing 导入和代表性用例的逐词结果，再从独立解压目录清空 CUDA 工具链环境，运行本地 HTTP 推理。

配置 `args` 支持 `--batch 4 --spec 0`，扩池可加 `--kv-expand-reserve-mib 1024`。使用 Qwen4 DFlash2 时，先用包内 `scripts/dflash2_pack.py` 转换草稿权重，再指定 `--draft dflash2 --draft-model ./out.pack --draft-vocab ./data/draft_vocab_qwen_64k.bin --spec 6`。两种传输都可用。

## v0.1.0 实测摘要

测试机为 Windows 11、Ryzen 9 5950X、128 GiB DDR4、两张魔改 RTX 2080 Ti 22GB、PCIe 3.0 ×8、NVLink NV2 桥、驱动 621.14、CUDA 13.5.37。原基准和并发矩阵每路生成 256 词元，4 × 256K 扩池实测每路生成 640 词元。完整记录见 [v0.1.0 实测](docs/BENCHMARKS_V010_2080TI.md)。

- **Q4（`UD-IQ4_XS`）· 512K 配置 · MTP。** 单路生成从 8K 的 198.2 tok/s 降到 480K 的 129.4 tok/s；4 路各 120K 聚合 381.0 tok/s，每路平均 95.2 tok/s。全部路由专家和稠密计算层权重驻显存，量化格式不变；PLE 嵌入表按 Qwen4 架构留在主机内存。
- **Q4（`UD-IQ4_XS`）· 4 × 256K → 640 · MTP。** NVLink / HostRing 的预填充为 3,000.9 / 2,776.5 tok/s，聚合解码为 319.6 / 289.2 tok/s，每路平均 79.9 / 72.3 tok/s。共享 KV 池扩至 1,144,704 / 1,170,624 槽位，全重叠 3.52 s / 3.73 s，每卡剩余 846 / 848 MiB，路由专家 100% 驻显存，KV 暂停均为 0 次。
- **同机对照 llama.cpp `b13101`。** 同一 GGUF、都不开推测时，8K 预填充 4,000 对 2,981 tok/s（1.34×），8K 后生成 144.5 对 78.5 tok/s（1.84×），对比的是 llama.cpp 较快的 `layer` 模式。
- **有 / 无 NVLink。** HostRing 构建（CMake `OMNITP_NVLINK_P2P=OFF`）禁用 NVLink，走主机锁页内存传输，在同一台机器上复测，未物理拆桥。[并发矩阵](docs/BENCHMARKS_V010_2080TI.md#concurrency-matrix)覆盖 6 种模型与量化组合，逐项对照两种传输在 1、2、4、8、16 路下的表现，60 条用例全部通过。
- **质量。** 491,520 词元长文正中间埋入的密钥，在单次实测中原样答出。`Q8_0` 在历史档案中另有 20/20 长文大海捞针命中。

更早的历史数据见[实测档案](docs/BENCHMARKS_2080TI_22GB.md)。

## 工程结构

1. **通信。** 双卡共同计算每一层。NVLink 在计算核内直写对端显存，HostRing 经锁页内存中转。
2. **调度与显存。** 多路请求共用 CUDA Graph 和一个 KV 池。动态专家池可把冷专家槽位借给 KV；未挂载 MTP 时裁掉 MTP 专用 KV 槽位。`FNX_KV_EXPAND_RESERVE_MIB` 默认未设置，沿用初版的固定池分配。在 `FNX_ARENA=0` 下设置该变量后，以各卡预留指定 MiB 后可容纳的页数为准，按其中最小值扩充共享 KV 池。4 × 256K 实测预留 1,024 MiB。
3. **计算。** QSA 稀疏注意力是 Qwen4 的原生结构，引擎只优化它的计算核。低比特专家直接读取打包权重，SM75 按窗口形状选用 INT8 Tensor Core。其他架构、Linux、多于双卡及 AMD HIP 的验证状态见[硬件表](README.md#硬件和平台验证)。

构建入口为 [Windows 脚本](scripts/build_omnitp.ps1) 和 [Linux 脚本](scripts/build_omnitp.sh)，需要 CMake 3.25+（见 [scripts/split_cmake/CMakeLists.txt](scripts/split_cmake/CMakeLists.txt) 第 1 行），默认输出到仓库外的 `../OmniTP-build/`。现成启动配置在 [configs/](configs/)，模型路径按 `hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir ./models` 的落盘位置填写。

统一入口以 C++17 构建，在运行时加载 NVIDIA Driver API。它用 GGUF 的架构和三项几何数据区分 Qwen4 和 Flash-Next，再用同算力显卡的卡数与双向 P2P 能力选模块。有可用 P2P 和 NVLink 模块时使用 NVLink，否则使用 HostRing。路由写到标准错误，标准输出留给引擎协议。

入口优先查找 `engines/omnitp-<model>-sm<arch>-tp<cards>-<transport>`，然后查找源码构建的 `<model>-sm<arch>-<transport>/split/omnitp-tp<cards>`。Windows 模块加 `.exe` 后缀，由带自动清理的 Job 托管。Linux 由模块直接替换启动器进程。Windows 优先搜索旁边的 `runtime/`，Linux 将它放到 `LD_LIBRARY_PATH` 首位。

仅构建启动器和纯 CPU 单测时，配置 CMake 参数 `-DOMNITP_LAUNCHER_ONLY=ON`。制作 Windows 绿色包时，运行 `.\scripts\package_omnitp.ps1 -Version v0.3.0 -OutDir ..\OmniTP-release-packages\v0.3.0`，将 v0.3.0 和外部校验清单放入独立目录，避免覆盖旧版清单。解压后按 `QUICKSTART.txt` 导出分词器并启动服务，无需克隆仓库。压缩包附带模块、运行库、配置、许可证和快速开始。 [打包脚本](scripts/package_omnitp.ps1) · [v0.1.0 发布页](https://github.com/Assassin114/OmniTP/releases/tag/v0.1.0)

## 仓库维护

`origin` 对应 [Assassin114/OmniTP](https://github.com/Assassin114/OmniTP)，`upstream` 对应 [Niko1221/Strata](https://github.com/Niko1221/Strata)。合并上游时在单独分支进行，运行仓库检查后再合入主分支。仓库内的工程说明见 [AGENTS.md](AGENTS.md)。

拉取上游时使用 `git fetch upstream --no-tags`。本仓自 `v0.1.0` 起的标签专用于 OmniTP 发布。

从仓库根目录运行 `python tools/render_readme_charts.py`。脚本默认读取仓内的 `docs/benchmarks/v010-conc-matrix.csv`，将 v0.1.0 的 60 项实测重绘为 12 张中英文 SVG，另从 [v0.3.0 矩阵](docs/benchmarks/v030-matrix.csv) 重绘两张 Qwen4 并发图。 [绘图脚本](tools/render_readme_charts.py) · [并发矩阵 CSV](docs/benchmarks/v010-conc-matrix.csv)

## 路线图与协议

项目使用 [MIT 协议](LICENSE)，感谢 [Niko1221/Strata](https://github.com/Niko1221/Strata) 与 [johnfink8/sfnx](https://github.com/johnfink8/sfnx)。
