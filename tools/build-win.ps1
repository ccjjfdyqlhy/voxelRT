# ---------------------------------------------------------------- build-win
# Build V2RT on Windows (MSVC + CUDA + OptiX).
#
#   tools\build-win.ps1 [-Arch 89] [-BuildDir build-win] [-Target voxelrt]
#
# The script sets up the Visual Studio developer environment (so cl.exe and
# the Windows SDK are on PATH), points CMake at the CUDA toolkit and then
# configures + builds. It is the Windows counterpart of tools/build.sh.
#
#   -Arch     CUDA architecture (default 89 = RTX 40 series laptop)
#   -BuildDir build directory, relative to the source root (default build-win)
#   -Target   build only this target (default: everything)
#   -Clean    wipe the build directory before configuring

[CmdletBinding()]
param(
    [string]$Arch     = '89',
    [string]$BuildDir = 'build-win',
    [string]$Target   = '',
    [switch]$Clean,
    [switch]$ConfigureOnly,
    [switch]$Test
)

$ErrorActionPreference = 'Stop'
$srcDir = Split-Path -Parent $PSScriptRoot
$buildPath = Join-Path $srcDir $BuildDir

Write-Host "[build-win] source: $srcDir"
Write-Host "[build-win] build:  $buildPath"

# --- Visual Studio developer environment --------------------------------
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw "vswhere not found: $vswhere" }

$vsRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsRoot) { $vsRoot = & $vswhere -latest -products * -property installationPath }
if (-not $vsRoot) { throw 'no Visual Studio installation found' }
Write-Host "[build-win] VS: $vsRoot"

Import-Module (Join-Path $vsRoot 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll') -ErrorAction Stop
Enter-VsDevShell -VsInstallPath $vsRoot -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw 'cl.exe is not on PATH after Enter-VsDevShell'
}
Write-Host "[build-win] cl:  $((Get-Command cl.exe).Source)"

# --- CUDA ----------------------------------------------------------------
if (-not $env:CUDA_PATH) {
    foreach ($cand in @('C:\CUDA-12.8', 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8')) {
        if (Test-Path (Join-Path $cand 'bin\nvcc.exe')) { $env:CUDA_PATH = $cand; break }
    }
}
if (-not $env:CUDA_PATH -or -not (Test-Path (Join-Path $env:CUDA_PATH 'bin\nvcc.exe'))) {
    throw "nvcc not found (CUDA_PATH='$env:CUDA_PATH')"
}
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
Write-Host "[build-win] CUDA: $env:CUDA_PATH"

# --- cmake / ninja -------------------------------------------------------
if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) {
    $cmake = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\Scripts\cmake.exe'
    if (Test-Path $cmake) { $env:PATH = (Split-Path $cmake) + ";$env:PATH" }
}
if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) { throw 'cmake not found' }
if (-not (Get-Command ninja.exe -ErrorAction SilentlyContinue)) {
    $ninja = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\Scripts\ninja.exe'
    if (Test-Path $ninja) { $env:PATH = (Split-Path $ninja) + ";$env:PATH" }
}

# --- configure + build ----------------------------------------------------
if ($Clean -and (Test-Path $buildPath)) { Remove-Item -Recurse -Force $buildPath }

# NOTE: the -D arguments must be quoted, otherwise PowerShell does not expand
# the variables inside them ("-DCMAKE_CUDA_ARCHITECTURES=$Arch" stays literal).
& cmake -S $srcDir -B $buildPath -G Ninja `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH\bin\nvcc.exe" `
    "-DCMAKE_CUDA_ARCHITECTURES=$Arch"
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }
if ($ConfigureOnly) { Write-Host '[build-win] configure only'; exit 0 }

$buildArgs = @('--build', $buildPath, '--parallel')
if ($Target) { $buildArgs += @('--target', $Target) }
& cmake @buildArgs
if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }
Write-Host '[build-win] done'
