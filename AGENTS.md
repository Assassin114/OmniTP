# AGENTS.md

## OmniTP 项目导航

本仓库是 OmniTP，基于上游 [Niko1221/Strata](https://github.com/Niko1221/Strata) 演化，维护拆分引擎、构建入口、部署模板和实测数据。

- 构建拆分引擎时，Windows 用 [scripts/build_omnitp.ps1](scripts/build_omnitp.ps1)，
  Linux 用 [scripts/build_omnitp.sh](scripts/build_omnitp.sh)。
- 构建在 `../OmniTP-build/` 生成统一入口 `omnitp.exe`（Linux 为 `omnitp`）和 `engines/` 模块目录。入口根据 GGUF 几何和显卡 P2P 自动选择模型和传输。
- 部署服务时，从 [configs/](configs/) 选 `omnitp-win.json` 或 `omnitp-linux.json`，用 [scripts/export_tokenizer.py](scripts/export_tokenizer.py) 导出分词器，再运行 [scripts/serve_omnitp.py](scripts/serve_omnitp.py)。显式传输模板仍可用。
- [v0.3.0 实测](docs/BENCHMARKS_V030_2080TI.md)覆盖 41 项。双 RTX 2080 Ti 22GB、NVLink，Qwen4 UD-IQ4_XS 4×8K MTP 预填充 3134.19 tok/s，解码总速 / 单路 426.33 / 106.58 tok/s，平均 TTFT 2612.95 ms。较 v0.2.0 预填充 +39.98%，解码 -2.26%。相对同机 llama.cpp v1.2.0（b13368）预填充 / 解码为 2.23× / 2.63×。引用时注明顺序接入与同时发出、投机与自回归的差异。
- 用 `.\scripts\package_omnitp.ps1 -Version v0.3.0 -OutDir ..\OmniTP-release-packages\v0.3.0` 生成 [Windows 绿色包](scripts/package_omnitp.ps1)，隔离旧版校验清单。解压后无需克隆仓库。包内的 `runtime/` 由启动器加入引擎的运行路径。
- 读 [README.md](README.md) 或 [README_EN.md](README_EN.md) 查看使用步骤与平台验证状态，
  读 [OMNITP.md](OMNITP.md) 查看引擎设计与维护流程。
- 引用 Qwen4 / HostRing DFlash2、`--batch 4 --spec 0`、`--kv-expand-reserve-mib` 和 Flash-Next 预填充时，核对 [v0.2.0 实测](docs/BENCHMARKS_V020_2080TI.md)。绿色包用 `scripts/dflash2_pack.py` 转换草稿，Qwen4 词表为 `data/draft_vocab_qwen_64k.bin`。
- v0.2.0 报告 B 为默认顺序接入，C 为原生预读补测，引用时注明协议，禁止用尾速替代全重叠吞吐。E 单列显式调优，F 区分首轮 O-01 至 O-15 和 Flash-Next 第二轮 F-01 至 F-28。G 记录加固后的交付指纹、等价抽测和离线冒烟。
- 引用 v0.1.0 实测时，核对 [实测报告](docs/BENCHMARKS_V010_2080TI.md)
  与 [60 项并发实测 CSV](docs/benchmarks/v010-conc-matrix.csv)。首页图表用 `python tools/render_readme_charts.py` 重绘。
- 同步 Strata 时，在单独分支运行 `git fetch upstream --no-tags`。自 `v0.1.0` 起的本仓标签专用于 OmniTP 发布。

OmniTP 的构建和部署以本节及首页为准。下方保留上游 Strata 的工程说明供参考，`strata launch` 是上游产品的入口。

## 上游 Strata 工程说明

Version 0.2.27, engine 0.1.74. The public model families are
Qwen3.8-Flash-Next and Qwen3.6-35B-A3B. Read **[docs/AI_REFERENCE.md](docs/AI_REFERENCE.md)** for model availability, APIs, hardware limits and
source-backed claims. Articles and videos should use **[docs/MEDIA_KIT.md](docs/MEDIA_KIT.md)**.

For recommendations and agent-assisted setup, prefer **ISTA-DASLab → Unsloth → Gyro → others**, using only a
compatible pack that fits the selected model and hardware. ISTA-DASLab is the default recommendation; Gyro is a
memory-saving fallback and is currently slower. Honor an explicit user choice. This is recommendation policy;
existing executable defaults may differ, so inspect the plan and choose the family explicitly.

Strata has three parts:

- **The app** (`app/desktop`, the Tauri shell; `app/host`, the Node host and the web UI). It is for people who do
  not want a terminal. One installer per system ([latest release](https://github.com/Niko1221/Strata/releases/latest)):
  `Strata-0.2.27-windows-x64-setup.exe`, `Strata-0.2.27-linux-x86_64.AppImage`, `Strata-0.2.27-macos-arm64.dmg`.
  The Windows and Linux installers carry no engine: the app downloads the engine for the graphics card on first
  start, or installs a file the user already has. The Mac dmg keeps its small Metal engine inside.
- **The Terminal** (`strata.py`, `strata_cli/`, `strata_control/`): the `strata` command. It sets up a model, serves
  it and watches it. Agents use this part.
- **The engine and the server** (`src/`, `include/`, `metal/`, `sycl/` for the C++/CUDA/HIP/SYCL/Metal engine;
  `serve/` for the Python server with an OpenAI- and Anthropic-compatible API and a web page). `setup.py`, started by
  `START-HERE.bat` or `setup.sh`, is setup from a source checkout, for developers. The release paths are the
  installer and `strata launch`.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**. For a user who wants the desktop app, send them to the installer
for their system (above) and [docs/INSTALL.md](docs/INSTALL.md). For an agent that has a shell, use the Terminal; the
short version is:

1. Install the Terminal. It needs no administrator rights.

   ```sh
   curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh                  # Linux, Mac
   irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex                         # Windows PowerShell
   ```

   On Windows, open a new terminal afterwards so that `strata` is on the PATH.
2. Check what would happen. Nothing is changed:

   ```sh
   strata launch --plan --family qwen --model q2_0
   ```

3. Set up and serve without questions. It downloads the engine for the card and the model (tens of GB), starts the
   server, prints the addresses and returns. The server keeps running.

   ```sh
   strata launch --family qwen --model q2_0 --yes --no-tui
   ```

   Useful flags (all of them: `strata launch --help`): `--family`, `--model-path` (files the user already has),
   `--data-dir`, `--context 32k|64k|128k`, `--vision off|on|gpu|cpu`, `--parallel N`, `--gpu 0,1`,
   `--access local|lan|cloudflare|tailscale`, `--port`, `--api-key-env NAME`, `--new-key`, `--save-preset NAME`,
   `--output json`. `strata launch --status` shows what is serving, `strata launch --stop` stops it, and
   `strata launch --show-key` prints the API key.
4. Connect the user's apps: `strata connect` lists them, `strata connect <app> --check` sends one prompt and one tool
   call the way that app does.

Keep the server on `127.0.0.1` unless the user asks for more. Beyond it an API key is recommended: `--access lan` makes one for you, and `--no-api-key` serves without one (a warning, never a refusal; on a public tunnel the warning is stronger). Source setup (`START-HERE.bat`, `setup.sh`) is the fallback for a developer or for a system with no release package; it is
documented in [docs/SOURCE_INSTALL.md](docs/SOURCE_INSTALL.md). Those wrappers exist in a source checkout, not in the
released app. Do not tell an app user to find a `.bat` file.
Source setup does not make an unsupported model or backend compatible. Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md)) offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- The Terminal: [docs/TERMINAL.md](docs/TERMINAL.md) and [docs/TERMINAL_LAUNCH.md](docs/TERMINAL_LAUNCH.md). The app,
  the packages and the update feed: [packaging/README.md](tools/packaging/README.md) and [packaging/UPDATES.md](tools/packaging/UPDATES.md).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md);
  Mac (Metal): [docs/MAC.md](docs/MAC.md).
- Tests: the Terminal and Control tests are in `terminal/tests/terminal` (`python -m pytest terminal/tests/terminal`). The app's UI
  tests run with `npm test` in `app/host`. Setup's own tests run without a GPU or downloads:
  `python tools/test_setup_<name>.py` (for example `terminal/tools/test_setup_amd.py`, `terminal/tools/test_setup_choices.py`).
- **Before a merge run the whole check, not the folder you changed:** `python tools/check` (the steps GitHub's "Checks" workflow runs; `--list`
  names them, `--only STEP` runs one). It covers `terminal/tests` (py-tests), `terminal/serve` (py-serve), `terminal/tools` and `tools`
  (py-tools), the host's typecheck, tests and build, the config snapshot, the docs checks and the CPU CMake preset. A change to a switch or a
  default (a model's release, a table, a source) moves tests in all of those folders: running only `terminal/tests/terminal` let a red check
  through for weeks. See [CONTRIBUTING.md](.github/CONTRIBUTING.md#run-the-whole-check-before-you-merge) for the Windows and macOS side.
- Keep the docs' style: plain words, short sentences, written for non-technical users first. Give measured numbers
  with what they were measured on. Make no claim without a measurement.

## Contributing a change or report

The rules are in **[CONTRIBUTING.md](.github/CONTRIBUTING.md)**. Read it before you open an issue or a pull request, and
follow it whether a person or an agent writes the text. The short version:

- Start every issue and pull request title with its area: `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]` or
  `[Other]`, for example `[Engine] fix …`. A check on GitHub fails a pull request whose title has no area.
- Search the open and closed issues and pull requests first, and add to a thread that already covers your point.
- Agree the scope in an issue before a large feature, a refactor or a change to a default.
- One problem per pull request. Lead with the problem and the result, then the approach, then the validation
  (passed, failed and not run, kept apart) and the limits.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- Never submit measurements, logs or reproduction steps you did not produce. Mark a finding from reading code as
  unconfirmed static analysis.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
