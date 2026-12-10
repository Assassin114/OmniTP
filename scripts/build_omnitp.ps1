[CmdletBinding()]
param(
    [ValidateSet('q4_35b', 'fnx')]
    [string]$Model = 'q4_35b',

    [ValidateSet('75', '80', '86', '89', '90', '120')]
    [string]$Arch = '75',

    [ValidateSet('nvlink', 'hostring', 'both')]
    [string]$Transport = 'both',

    [ValidateRange(2, 8)]
    [int]$Cards = 2,

    [string]$BuildRoot = '',

    [switch]$RunTests,

    [int]$Parallel = 4
)

$ErrorActionPreference = 'Stop'

if ($Model -eq 'fnx' -and $Cards -notin @(2, 3, 4)) {
    throw "Model 'fnx' supports -Cards 2, 3, or 4 (got $Cards)."
}
if ($Model -eq 'q4_35b' -and $Cards -notin @(2, 4, 8)) {
    throw "Model 'q4_35b' supports -Cards 2, 4, or 8 (got $Cards)."
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$SplitWrapper = Join-Path $PSScriptRoot 'split_cmake'
if (-not (Test-Path (Join-Path $SplitWrapper 'CMakeLists.txt'))) {
    throw "Missing CMake wrapper at $SplitWrapper"
}

if ([string]::IsNullOrWhiteSpace($BuildRoot)) {
    $BuildRoot = Join-Path (Split-Path -Parent $RepoRoot) 'OmniTP-build'
}
New-Item -ItemType Directory -Force -Path $BuildRoot | Out-Null

$vsBaseX86 = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft Visual Studio'
$vsBase = Join-Path $env:ProgramFiles 'Microsoft Visual Studio'
$vsInstaller = Join-Path $vsBaseX86 'Installer'

function Find-VisualStudio {
    $vswhere = Join-Path $vsInstaller 'vswhere.exe'
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($vsPath) { $vsPath }
    }
    Join-Path $vsBaseX86 '2022\BuildTools'
    foreach ($edition in 'Community', 'Professional', 'Enterprise') {
        Join-Path $vsBase "2022\$edition"
    }
    Join-Path $vsBaseX86 '2019\BuildTools'
}

function Find-Vcvars64 {
    foreach ($candidate in $vsPaths) {
        $vcvars = Join-Path $candidate 'VC\Auxiliary\Build\vcvars64.bat'
        if (Test-Path $vcvars) { return $vcvars }
    }
    throw "Could not locate Visual Studio vcvars64.bat. Install VS 2022 Build Tools (Desktop development with C++)."
}

function Find-CudaPath {
    $candidates = @()
    if ($env:CUDA_PATH) { $candidates += $env:CUDA_PATH }
    $toolkitRoot = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path $toolkitRoot) {
        Get-ChildItem $toolkitRoot -Directory | Sort-Object Name -Descending | ForEach-Object {
            $candidates += $_.FullName
        }
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path (Join-Path $c 'bin\nvcc.exe'))) {
            return $c
        }
    }
    throw "Could not locate nvcc.exe. Set CUDA_PATH to your CUDA toolkit root."
}

function Find-ExtraPathDirs {
    $dirs = @()
    foreach ($vs in $vsPaths) {
        $b = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake'
        $ninjaDir = Join-Path $b 'Ninja'
        $cmakeBin = Join-Path $b 'CMake\bin'
        if (Test-Path (Join-Path $ninjaDir 'ninja.exe')) { $dirs += $ninjaDir }
        if (Test-Path (Join-Path $cmakeBin 'cmake.exe')) { $dirs += $cmakeBin }
    }
    return ($dirs | Select-Object -Unique)
}

$vsPaths = @(Find-VisualStudio | Select-Object -Unique)
$Vcvars64 = Find-Vcvars64
$CudaRoot = Find-CudaPath
$ExtraDirs = Find-ExtraPathDirs
$ExtraPathStr = (@((Join-Path $CudaRoot 'bin'), (Join-Path $CudaRoot 'bin\x64')) + $ExtraDirs) -join ';'

Write-Host "[OmniTP] vcvars64 : $Vcvars64"
Write-Host "[OmniTP] CUDA_PATH: $CudaRoot"
Write-Host "[OmniTP] BuildRoot: $BuildRoot"

$transports = if ($Transport -eq 'both') { @('nvlink', 'hostring') } else { @($Transport) }

function Invoke-CmdEnv([string]$CommandText) {
    $tmpCmd = Join-Path $env:TEMP ("omnitp_step_" + $PID + "_" + [guid]::NewGuid().ToString("N") + ".cmd")
    $lines = @(
        '@echo off',
        'chcp 65001 >nul',
        "set `"PATH=$vsInstaller;%PATH%`"",
        "call `"$Vcvars64`" >nul || exit /b 1",
        "set `"CUDA_PATH=$CudaRoot`"",
        "set `"PATH=$ExtraPathStr;%PATH%`"",
        $CommandText
    )
    try {
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllLines($tmpCmd, $lines, $utf8NoBom)
        & cmd.exe /d /c "`"$tmpCmd`""
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed with exit code ${LASTEXITCODE}: $CommandText"
        }
    } finally {
        if (Test-Path $tmpCmd) { Remove-Item -Force $tmpCmd -ErrorAction SilentlyContinue }
    }
}

$enginesDir = Join-Path $BuildRoot 'engines'
New-Item -ItemType Directory -Force -Path $enginesDir | Out-Null

foreach ($tr in $transports) {
    $nvlinkFlag = if ($tr -eq 'nvlink') { 'ON' } else { 'OFF' }
    $buildDir = Join-Path $BuildRoot "${Model}-sm${Arch}-${tr}"
    Write-Host ""
    Write-Host "=== [OmniTP] Building model=$Model arch=sm_$Arch cards=$Cards transport=$tr ==="
    Write-Host "    Dir: $buildDir"

    $cfgCmd = "cmake -G Ninja -S `"$SplitWrapper`" -B `"$buildDir`" " +
              "-DCMAKE_BUILD_TYPE=Release " +
              "-DCMAKE_CUDA_ARCHITECTURES=$Arch " +
              "-DSTRATA_SPLIT_ARCH=$Arch " +
              "-DSTRATA_SPLIT_CARDS=$Cards " +
              "-DSTRATA_SPLIT_MODEL=$Model " +
              "-DOMNITP_NVLINK_P2P=$nvlinkFlag " +
              "-DSTRATA_BUILD_TESTS=ON"
    Invoke-CmdEnv $cfgCmd

    $bldCmd = "cmake --build `"$buildDir`" --parallel $Parallel"
    Invoke-CmdEnv $bldCmd

    $exePath = Join-Path $buildDir "split\omnitp-tp$Cards.exe"
    if (-not (Test-Path $exePath)) {
        throw "Expected binary missing: $exePath"
    }
    Copy-Item -LiteralPath (Join-Path $buildDir 'omnitp.exe') -Destination (Join-Path $BuildRoot 'omnitp.exe') -Force
    $modulePath = Join-Path $enginesDir "omnitp-${Model}-sm${Arch}-tp${Cards}-${tr}.exe"
    Copy-Item -LiteralPath $exePath -Destination $modulePath -Force
    Write-Host "[OmniTP] Built: $modulePath"

    if ($RunTests) {
        Write-Host "=== [OmniTP] Running unit tests ($Model sm_$Arch $tr) ==="
        $testCmd = "ctest --test-dir `"$buildDir`" --output-on-failure --timeout 120"
        Invoke-CmdEnv $testCmd
    }
}

Write-Host ""
Write-Host "[OmniTP] Launcher: $(Join-Path $BuildRoot 'omnitp.exe')"
