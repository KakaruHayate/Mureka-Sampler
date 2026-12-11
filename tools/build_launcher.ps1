# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2026 Kakaru
#
# Build tools/launcher/mureka-resampler.exe (the P0 UTAU-protocol launcher).
#
# OpenUtau only knows about two kinds of external tool (Resamplers/ and
# Wavtools/) and calls them with absolute paths + positional UTAU arguments.
# The shim forwards the raw command line to `python tools/mureka_sampler.py`.
# Copy the resulting exe into BOTH folders of an OpenUtau install:
#
#   <OpenUtau>/Resamplers/mureka-resampler.exe
#   <OpenUtau>/Wavtools/mureka-resampler.exe
#
# Prefers MSVC via vswhere, falls back to gcc/clang if present.
# Usage:  pwsh -File tools/build_launcher.ps1 [-Verify]
param(
    [switch]$Verify
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$src = Join-Path $here 'launcher\mureka_resampler.c'
$out = Join-Path $here 'launcher\mureka-resampler.exe'
if (-not (Test-Path $src)) { throw "source not found: $src" }

function Build-WithGcc([string]$gcc) {
    Write-Host "[launcher] gcc: $gcc"
    & $gcc -O2 -s -municode -o $out $src
    if ($LASTEXITCODE -ne 0) { throw "gcc failed ($LASTEXITCODE)" }
    return 'gcc'
}

function Build-WithMsvc {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return $null }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { return $null }
    $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path $vcvars)) { return $null }
    Write-Host "[launcher] MSVC: $vcvars"
    $cmd = "call `"$vcvars`" >nul && cl /nologo /O2 /W3 /utf-8 /Fe:`"$out`" `"$src`" /link /SUBSYSTEM:CONSOLE"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) { throw "cl failed ($LASTEXITCODE)" }
    Remove-Item -Force (Join-Path $here 'launcher\mureka_resampler.obj') -ErrorAction SilentlyContinue
    return 'msvc'
}

$toolchain = $null
foreach ($c in @('cl', 'gcc', 'clang')) {
    $cmd = Get-Command $c -ErrorAction SilentlyContinue
    if (-not $cmd) { continue }
    if ($c -eq 'cl') { $toolchain = Build-WithMsvc } else { $toolchain = Build-WithGcc $cmd.Source }
    if ($toolchain) { break }
}
if (-not $toolchain) {
    $toolchain = Build-WithMsvc
}
if (-not $toolchain) {
    throw "no C compiler found (need MSVC via vswhere, or gcc/clang on PATH)"
}

$fi = Get-Item $out
Write-Host ("[launcher] built {0} ({1:N0} bytes, {2})" -f $fi.FullName, $fi.Length, $toolchain)

if ($Verify) {
    Write-Host "[launcher] verify: forwarding argv to python..."
    $python = if ($env:MUREKA_PYTHON) { $env:MUREKA_PYTHON } else { 'python' }
    & $out --dump-config | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "launcher verification failed (exit $LASTEXITCODE)" }
    Write-Host "[launcher] ok: python=$python forwarded --dump-config"
}
