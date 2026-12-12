[CmdletBinding()]
param(
    [ValidatePattern('^v\d+\.\d+\.\d+([.-][A-Za-z0-9.-]+)?$')]
    [string]$Version = 'v0.2.0',
    [ValidateSet('75', '80', '86', '89', '90', '120')]
    [string]$Arch = '75',
    [ValidateRange(2, 8)]
    [int]$Cards = 2,
    [string]$BuildRoot = '',
    [string]$OutDir = '',
    [string]$CudaPath = $env:CUDA_PATH,
    [ValidateSet('q4_35b', 'fnx')]
    [string[]]$Models = @('q4_35b', 'fnx'),
    [ValidateSet('nvlink', 'hostring')]
    [string[]]$Transports = @('nvlink', 'hostring')
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$parent = Split-Path -Parent $repo
if (!$BuildRoot) { $BuildRoot = Join-Path $parent 'OmniTP-build' }
if (!$OutDir) { $OutDir = Join-Path $parent 'OmniTP-release-packages' }
if (!$CudaPath) { throw 'Set -CudaPath or CUDA_PATH to the toolkit used to build the engines.' }
if (!$Models.Count -or !$Transports.Count) { throw 'Select at least one model and transport.' }
$BuildRoot = (Resolve-Path -LiteralPath $BuildRoot).Path
$CudaPath = (Resolve-Path -LiteralPath $CudaPath).Path

$nvcc = Join-Path $CudaPath 'bin/nvcc.exe'
$nvccVersion = (& $nvcc --version) -join ' '
if ($LASTEXITCODE -ne 0 -or $nvccVersion -notmatch 'release\s+(13\.\d+)') {
    throw 'Expected the CUDA 13 toolkit used to build the engines.'
}
$cudaVersion = $Matches[1]
$zipName = "OmniTP-$Version-win64-sm$Arch-cuda$cudaVersion.zip"

$runtimeFiles = @{}
foreach ($name in @('cublas64_13.dll', 'cublasLt64_13.dll', 'cudart64_13.dll')) {
    $dll = @('bin/x64', 'bin') | ForEach-Object { Join-Path (Join-Path $CudaPath $_) $name } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (!$dll) { throw "Missing CUDA runtime library $name under $CudaPath." }
    $runtimeFiles[$name] = $dll
}
$eula = @('EULA.txt', 'LICENSE', 'LICENSE.txt') | ForEach-Object { Join-Path $CudaPath $_ } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (!$eula) { throw "Missing CUDA license text under $CudaPath." }

$vswhere = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ($LASTEXITCODE -ne 0 -or !$vs) { throw 'Cannot locate the Visual Studio C++ redistributable.' }
$redist = Get-ChildItem (Join-Path $vs 'VC/Redist/MSVC') -Directory |
    Where-Object Name -Match '^\d+\.\d+\.\d+$' | Sort-Object { [version]$_.Name } -Descending |
    ForEach-Object { Get-ChildItem (Join-Path $_.FullName 'x64') -Directory -Filter 'Microsoft.VC*.CRT' -ErrorAction SilentlyContinue } |
    Select-Object -First 1
if (!$redist) { throw 'Cannot locate the x64 Visual C++ runtime DLLs.' }
foreach ($name in @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')) {
    $runtimeFiles[$name] = Join-Path $redist.FullName $name
}

$moduleFiles = @{}
foreach ($model in ($Models | Select-Object -Unique)) {
    foreach ($transport in ($Transports | Select-Object -Unique)) {
        $name = "omnitp-$model-sm$Arch-tp$Cards-$transport.exe"
        $path = Join-Path $BuildRoot "engines/$name"
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
            $path = Join-Path $BuildRoot "$model-sm$Arch-$transport/split/omnitp-tp$Cards.exe"
        }
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing engine $name." }
        $moduleFiles[$name] = $path
    }
}

$utf8 = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.IO.Compression.FileSystem
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path
$zipPath = Join-Path $OutDir $zipName
$id = [guid]::NewGuid().ToString('N')
$tempRoot = $BuildRoot
$staging = [IO.Path]::GetFullPath((Join-Path $tempRoot "omnitp-package-$id"))
$tempZip = Join-Path $OutDir ".$id.zip"
$tempSums = Join-Path $OutDir ".$id.sha256"
try {
    foreach ($directory in @('engines', 'runtime', 'configs', 'notices', 'data', 'scripts')) {
        New-Item -ItemType Directory -Path (Join-Path $staging $directory) -Force | Out-Null
    }
    Copy-Item -LiteralPath (Join-Path $BuildRoot 'omnitp.exe') -Destination $staging
    foreach ($item in $moduleFiles.GetEnumerator()) {
        Copy-Item -LiteralPath $item.Value -Destination (Join-Path $staging "engines/$($item.Key)")
    }
    foreach ($item in $runtimeFiles.GetEnumerator()) {
        Copy-Item -LiteralPath $item.Value -Destination (Join-Path $staging "runtime/$($item.Key)")
    }
    foreach ($name in @('omnitp-win.json', 'omnitp-q4-win-nvlink.json', 'omnitp-q4-win-hostring.json')) {
        $config = Get-Content -LiteralPath (Join-Path $repo "configs/$name") -Raw -Encoding UTF8 | ConvertFrom-Json
        $config.exe = './omnitp.exe'
        [IO.File]::WriteAllText((Join-Path $staging "configs/$name"), ($config | ConvertTo-Json -Depth 10), $utf8)
    }
    foreach ($name in @('draft_vocab_en.bin', 'draft_vocab_qwen_64k.bin', 'expert-routes.bin')) {
        Copy-Item -LiteralPath (Join-Path $repo "engine/src/split/data/$name") -Destination (Join-Path $staging 'data')
    }
    foreach ($name in @('serve_omnitp.py', 'export_tokenizer.py')) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination (Join-Path $staging 'scripts')
    }
    # Reuse the bundled converter. Its CLI treats --help as a missing argument.
    $packEntry = @'
from pathlib import Path
import runpy
import sys

converter = runpy.run_path(str(Path(__file__).resolve().parents[1] / "terminal/tools/dflash2_pack.py"))
if sys.argv[1:] in (["-h"], ["--help"]):
    print(converter["__doc__"].replace("tools/dflash2_pack.py", "scripts/dflash2_pack.py"))
else:
    converter["main"]()
'@
    [IO.File]::WriteAllText((Join-Path $staging 'scripts/dflash2_pack.py'), $packEntry, $utf8)

    # Python modules reachable from the service and tokenizer, including lazy imports.
    $terminal = Join-Path $repo 'terminal'
    $runtimePatterns = @(
        'requirements.txt', 'setup.py', 'serve/*.py', 'serve/server_parts/*.py', 'serve/chat_template.jinja',
        'data/*.json', 'data/*.bin', 'strata_control/update_keys.json',
        'strata_cli/__init__.py', 'strata_cli/bench.py', 'strata_cli/bench_facts.py',
        'strata_cli/bench_standard.py', 'strata_cli/cli.py', 'strata_cli/client.py',
        'strata_cli/completion.py', 'strata_cli/connections.py', 'strata_cli/consoleinfo.py',
        'strata_cli/dashboard.py', 'strata_cli/detail_dashboard.py', 'strata_cli/drafting_cmd.py',
        'strata_cli/handover.py', 'strata_cli/launch/__init__.py', 'strata_cli/launch/access.py',
        'strata_cli/launch/adopt.py', 'strata_cli/launch/app.py', 'strata_cli/launch/catalog.py',
        'strata_cli/launch/check.py', 'strata_cli/launch/cmd.py', 'strata_cli/launch/custom.py',
        'strata_cli/launch/harness.py', 'strata_cli/launch/library.py', 'strata_cli/launch/modelstate.py',
        'strata_cli/launch/monitor_ext.py', 'strata_cli/launch/params.py', 'strata_cli/launch/runner.py',
        'strata_cli/launch/screens.py', 'strata_cli/launch/settings.py', 'strata_cli/launch/store.py',
        'strata_cli/launch/widgets.py', 'strata_cli/logs.py', 'strata_cli/models_explain.py',
        'strata_cli/monitor.py', 'strata_cli/monitor_commands.py', 'strata_cli/nav.py',
        'strata_cli/noinput.py', 'strata_cli/overview.py', 'strata_cli/render.py',
        'strata_cli/split_cmd.py', 'strata_cli/topo_cmd.py', 'strata_cli/tune_commands.py',
        'strata_cli/update_cmd.py', 'strata_control/__init__.py', 'strata_control/acquisition.py',
        'strata_control/amd_four_card.py', 'strata_control/arg_layers.py', 'strata_control/atomic.py',
        'strata_control/autotune.py', 'strata_control/benchmarking.py', 'strata_control/calibration.py',
        'strata_control/calibration_jobs.py', 'strata_control/cfg_paths.py', 'strata_control/cgroup_memory.py',
        'strata_control/childenv.py', 'strata_control/components.py', 'strata_control/control_paths.py',
        'strata_control/conversation_cache_size.py', 'strata_control/custom_models.py', 'strata_control/default_context.py',
        'strata_control/discovery.py', 'strata_control/doctor.py', 'strata_control/draft_layer.py',
        'strata_control/drafting.py', 'strata_control/drafting_fetch.py', 'strata_control/driver_floor.py',
        'strata_control/engine_component.py', 'strata_control/engine_library.py', 'strata_control/engine_update.py',
        'strata_control/feed.py', 'strata_control/feed_models.py', 'strata_control/fit_label.py',
        'strata_control/folder_use.py', 'strata_control/folders.py', 'strata_control/gguf_preflight.py',
        'strata_control/gpu_fit.py', 'strata_control/gpu_roles.py', 'strata_control/hipblaslt_tuning.py',
        'strata_control/hy4_family.py', 'strata_control/hy4_fit.py', 'strata_control/hy4_flash.py',
        'strata_control/hy4_gguf.py', 'strata_control/inkling_family.py', 'strata_control/inkling_fit.py',
        'strata_control/inkling_probe.py', 'strata_control/inkling_probe_prompts.py', 'strata_control/intel_app.py',
        'strata_control/intel_spec.py', 'strata_control/journal.py', 'strata_control/ling32_family.py',
        'strata_control/ling32_fit.py', 'strata_control/local_engine.py', 'strata_control/longpath.py',
        'strata_control/loopback.py', 'strata_control/mac_fit.py', 'strata_control/management.py',
        'strata_control/models.py', 'strata_control/models_move.py', 'strata_control/native_helpers.py',
        'strata_control/netpolicy.py', 'strata_control/offline.py', 'strata_control/ornith_types.py',
        'strata_control/own_path_fit.py', 'strata_control/owner_transport.py', 'strata_control/paths.py',
        'strata_control/posix_owner.py', 'strata_control/preset_marks.py', 'strata_control/presets.py',
        'strata_control/private_files.py', 'strata_control/procs.py', 'strata_control/profiles.py',
        'strata_control/q36_types.py', 'strata_control/qwen4_family.py', 'strata_control/qwen4_fit.py',
        'strata_control/reader_room.py', 'strata_control/readiness.py', 'strata_control/recipes.py',
        'strata_control/replica_profile.py', 'strata_control/retired.py', 'strata_control/runtime.py',
        'strata_control/setup_config.py', 'strata_control/shape_engine.py', 'strata_control/signing.py',
        'strata_control/speed_switches.py', 'strata_control/split_engine.py', 'strata_control/strata_manifest.py',
        'strata_control/sysinfo.py', 'strata_control/targets.py', 'strata_control/time_skip.py',
        'strata_control/tls.py', 'strata_control/transfer.py', 'strata_control/tune_api.py',
        'strata_control/tune_apply.py', 'strata_control/tune_engine.py', 'strata_control/tune_history.py',
        'strata_control/tune_knobs.py', 'strata_control/tune_machine.py', 'strata_control/tune_report.py',
        'strata_control/tune_session.py', 'strata_control/tuning.py', 'strata_control/uma_pool.py',
        'strata_control/updater.py', 'strata_control/user_args.py', 'strata_control/vision_reader.py',
        'strata_control/vram_fit.py', 'strata_control/winproc.py', 'tools/calibrate.py',
        'tools/dflash2_pack.py', 'tools/gguf_reader.py', 'tools/hy4_tokenizer.py',
        'tools/inkling_tokenizer.py', 'tools/ling32_tokenizer.py', 'tools/strata_tokenizer.py'
    )
    $files = foreach ($pattern in $runtimePatterns) { Get-Item -Path (Join-Path $terminal $pattern) }
    $files += Get-ChildItem -LiteralPath (Join-Path $terminal 'serve/web') -File -Recurse
    foreach ($file in $files) {
        if ($file.Name -match '^test_|_test\.py$|^mcp_fake_server\.py$' -or $file.FullName -match '[\\/]__pycache__[\\/]') { continue }
        $destination = Join-Path $staging ('terminal/' + $file.FullName.Substring($terminal.Length + 1))
        New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination $destination
    }
    Copy-Item -LiteralPath (Join-Path $repo 'LICENSE') -Destination (Join-Path $staging 'notices/LICENSE')
    $cudaNotice = @"
NVIDIA CUDA $cudaVersion runtime and cuBLAS
This package includes unmodified cublas64_13.dll, cublasLt64_13.dll and cudart64_13.dll.
The installed NVIDIA driver provides nvcuda.dll.

"@
    $cudaNotice += [IO.File]::ReadAllText($eula)
    [IO.File]::WriteAllText((Join-Path $staging 'notices/nvidia-cuda-runtime.txt'), $cudaNotice, $utf8)
    $vcNotice = @'
Microsoft Visual C++ Redistributable

This package includes unmodified msvcp140.dll, vcruntime140.dll and vcruntime140_1.dll
from the Visual Studio x64 redistributable. See the license terms of the Visual
Studio edition supplying the files and its REDIST.TXT list of distributable code.
https://visualstudio.microsoft.com/license-terms/
Copyright Microsoft Corporation. All rights reserved.
'@
    [IO.File]::WriteAllText((Join-Path $staging 'notices/microsoft-vc-runtime.txt'), $vcNotice, $utf8)
    $quickstart = @'
OmniTP Windows quick start (PowerShell)

1. Install a compatible NVIDIA driver, Python 3.10+. Open PowerShell in this unpacked folder.
2. Prepare the Python dependencies and model:
   python -m pip install -r terminal/requirements.txt huggingface_hub
   hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir ./models
3. Export the tokenizer and check the selected engine:
   python scripts/export_tokenizer.py --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out .
   .\omnitp.exe --omnitp-dry-run --native models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
4. Start the server from this folder:
   python scripts/serve_omnitp.py --config configs/omnitp-win.json --port 8080
5. In a second PowerShell window, send a request:
   '{"model":"Qwen4-35B-A3B-UD-IQ4_XS","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}' | curl.exe http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' --data-binary '@-'
'@
    [IO.File]::WriteAllText((Join-Path $staging 'QUICKSTART.txt'), "$Version`n`n$quickstart", $utf8)
    $sums = Get-ChildItem -LiteralPath $staging -File -Recurse | Sort-Object FullName | ForEach-Object {
        $relative = $_.FullName.Substring($staging.Length + 1).Replace('\', '/')
        "{0}  {1}" -f (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant(), $relative
    }
    [IO.File]::WriteAllLines((Join-Path $staging 'SHA256SUMS.txt'), [string[]]$sums, $utf8)
    [IO.Compression.ZipFile]::CreateFromDirectory($staging, $tempZip, [IO.Compression.CompressionLevel]::Optimal, $false)
    $zipHash = (Get-FileHash -LiteralPath $tempZip -Algorithm SHA256).Hash.ToLowerInvariant()
    [IO.File]::WriteAllLines($tempSums, [string[]]@("$zipHash  $zipName"), $utf8)
    Move-Item -LiteralPath $tempZip -Destination $zipPath -Force
    Move-Item -LiteralPath $tempSums -Destination (Join-Path $OutDir 'SHA256SUMS.txt') -Force
    Write-Host "[OmniTP] $zipPath ($((Get-Item -LiteralPath $zipPath).Length) bytes)"
} finally {
    if ($staging.StartsWith($tempRoot, [StringComparison]::OrdinalIgnoreCase) -and
        (Split-Path -Leaf $staging) -eq "omnitp-package-$id" -and (Test-Path -LiteralPath $staging)) {
        Remove-Item -LiteralPath $staging -Recurse -Force
    }
    foreach ($temporary in @($tempZip, $tempSums)) {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
    }
}
