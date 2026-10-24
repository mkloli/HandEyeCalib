# Algorithm regression: build and run sim cases, non-zero exit if any case fails
# Usage: powershell -ExecutionPolicy Bypass -File sim\run_regression.ps1
#        powershell -ExecutionPolicy Bypass -File sim\run_regression.ps1 -Only sim_idxmap,sim_ecc_gui
param([string[]]$Only = @())

$ErrorActionPreference = 'Stop'
$root   = Split-Path -Parent $PSScriptRoot
$simDir = Join-Path $root 'sim'
$core   = Join-Path $root 'HandEyeCalib\core'

$vcvars   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$ocvInc   = 'D:\lmk\software\opencv344\opencv\build\include'
$ocvLib   = 'D:\lmk\software\opencv344\opencv\build\x64\vc15\lib'
$eigenDir = 'D:\lmk\software\eigen3'

# core sources (no Qt dependency), linked into every case
$coreNames = @('IntrinsicsSolver.cpp', 'BoardDetector.cpp', 'HandEyeSolvers.cpp',
               'HandEyeRefiner.cpp', 'CloudSampler.cpp', 'PoseConvert.cpp')
$coreSrc = $coreNames | ForEach-Object { Join-Path $core $_ }

$tests = @('sim_ecc_gui', 'sim_idxmap', 'sim_3dpath',
           'sim_ecc', 'sim_allpairs', 'sim_reject', 'sim_multiframe',
           'sim_noise', 'sim_lockrot')
if ($Only.Count -gt 0) { $tests = ($Only -join ',') -split ',' | Where-Object { $_ } }

if (-not (Test-Path $vcvars)) { Write-Host "vcvars64.bat not found: $vcvars" -ForegroundColor Red; exit 2 }

$fail = @()
foreach ($t in $tests) {
    $src = Join-Path $simDir "$t.cpp"
    if (-not (Test-Path $src)) { Write-Host "[SKIP] $t (no source)" -ForegroundColor Yellow; continue }
    $exe = Join-Path $simDir "$t.exe"
    $cargs = @('/nologo', '/EHsc', '/std:c++17', '/O2', '/MD', '/W3', '/utf-8',
               "/I`"$core`"", "/I`"$eigenDir`"", "/I`"$ocvInc`"",
               "/Fe`"$t.exe`"", "`"$src`"") + $coreSrc +
              @('/link', "/LIBPATH:`"$ocvLib`"", 'opencv_world344.lib')
    $cmd = 'call "' + $vcvars + '" >nul 2>&1 && cd /d "' + $simDir + '" && cl ' + ($cargs -join ' ')
    $out = cmd /c $cmd 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[BUILD FAIL] $t" -ForegroundColor Red
        $out | Select-Object -Last 25 | ForEach-Object { Write-Host "    $_" }
        $fail += $t
        continue
    }
    $run = cmd /c "$exe" 2>&1
    $rc = $LASTEXITCODE
    Write-Host "---- $t (exit=$rc)" -ForegroundColor Cyan
    $run | ForEach-Object { Write-Host "    $_" }
    if ($rc -ne 0) { $fail += $t }
}

Write-Host ""
if ($fail.Count -eq 0) {
    Write-Host "ALL PASS ($($tests.Count) cases)" -ForegroundColor Green
    exit 0
}
Write-Host "FAILED: $($fail -join ', ')" -ForegroundColor Red
exit 1
