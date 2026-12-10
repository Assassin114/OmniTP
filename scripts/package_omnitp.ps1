[CmdletBinding()]
param(
    [ValidatePattern('^v\d+\.\d+\.\d+([.-][A-Za-z0-9.-]+)?$')]
    [string]$Version = 'v0.1.0',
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
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$staging = [IO.Path]::GetFullPath((Join-Path $tempRoot "omnitp-package-$id"))
$tempZip = Join-Path $OutDir ".$id.zip"
$tempSums = Join-Path $OutDir ".$id.sha256"
try {
    foreach ($directory in @('engines', 'runtime', 'configs', 'notices')) {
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

1. Install a compatible NVIDIA driver, Python 3.10+ and Git. In this unpacked folder:
   git clone --branch main https://github.com/Assassin114/OmniTP.git OmniTP-source
2. Prepare the Python dependencies and model:
   python -m pip install -r OmniTP-source/terminal/requirements.txt huggingface_hub
   hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir ./models
3. Export the tokenizer and check the selected engine:
   python OmniTP-source/scripts/export_tokenizer.py --gguf models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out .
   .\omnitp.exe --omnitp-dry-run --native models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
4. Start the server from this folder:
   python OmniTP-source/scripts/serve_omnitp.py --config configs/omnitp-win.json --port 8080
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
