# Algorithm regression: build and run the cases under sim\regression, non-zero exit if any fails
# Usage: powershell -ExecutionPolicy Bypass -File sim\run_regression.ps1
#        powershell -ExecutionPolicy Bypass -File sim\run_regression.ps1 -Only sim_idxmap,sim_ecc_gui
#        powershell -ExecutionPolicy Bypass -File sim\run_regression.ps1 -Slow   # include slow BA cases
# NOTE: keep this file ASCII-only (Windows PowerShell 5.1 reads .ps1 as ANSI, UTF-8 CJK breaks it)
param([string[]]$Only = @())

$ErrorActionPreference = 'Stop'
$root     = Split-Path -Parent $PSScriptRoot
$srcDir   = Join-Path $root 'sim\regression'
$buildDir = Join-Path $root 'sim\build'
$core     = Join-Path $root 'HandEyeCalib\core'

$vcvars   = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$ocvInc   = 'D:\lmk\software\opencv344\opencv\build\include'
$ocvLib   = 'D:\lmk\software\opencv344\opencv\build\x64\vc15\lib'
$ocvBin   = 'D:\lmk\software\opencv344\opencv\build\x64\vc15\bin'
$eigenDir = 'D:\lmk\software\eigen3'

# core sources (no Qt dependency) -> one static lib, built once
$coreNames = @('IntrinsicsSolver.cpp', 'BoardDetector.cpp', 'HandEyeSolvers.cpp',
               'HandEyeRefiner.cpp', 'CloudSampler.cpp', 'PoseConvert.cpp', 'JointBA.cpp')
$coreSrc = $coreNames | ForEach-Object { Join-Path $core $_ }
$coreObj = $coreNames | ForEach-Object { [IO.Path]::GetFileNameWithoutExtension($_) + '.obj' }

$tests = @('sim_ecc_gui', 'sim_idxmap', 'sim_3dpath', 'sim_h1h2', 'sim_m1m4', 'sim_m2m3',
           'sim_ecc', 'sim_allpairs', 'sim_reject', 'sim_multiframe',
           'sim_noise', 'sim_lockrot', 'sim_roundtrip', 'sim_ident',
           'sim_handeye', 'sim_ba', 'sim_ba2')
if ($Only.Count -gt 0) { $tests = ($Only -join ',') -split ',' | Where-Object { $_ } }

if (-not (Test-Path $vcvars)) { Write-Host "vcvars64.bat not found: $vcvars" -ForegroundColor Red; exit 2 }
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

# runtime search path for opencv_world344.dll
$env:PATH = "$ocvBin;$(Join-Path $root 'x64\Release');$(Join-Path $root 'sim');$env:PATH"

# ---- 1) core static lib (once) ----
$coreArgs = @('/nologo', '/EHsc', '/std:c++17', '/O2', '/MD', '/W3', '/utf-8', '/c',
              "/I`"$core`"", "/I`"$eigenDir`"", "/I`"$ocvInc`"") + $coreSrc
$cmd = 'call "' + $vcvars + '" >nul 2>&1 && cd /d "' + $buildDir + '" && cl ' + ($coreArgs -join ' ') +
       ' && lib /OUT:hccore.lib ' + ($coreObj -join ' ')
$out = cmd /c $cmd 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[BUILD FAIL] core library" -ForegroundColor Red
    $out | Select-Object -Last 25 | ForEach-Object { Write-Host "    $_" }
    exit 2
}
Write-Host "core library built" -ForegroundColor DarkGray

# ---- 2) each case ----
$fail = @()
foreach ($t in $tests) {
    $src = Join-Path $srcDir "$t.cpp"
    if (-not (Test-Path $src)) { Write-Host "[SKIP] $t (no source)" -ForegroundColor Yellow; continue }
    $cargs = @('/nologo', '/EHsc', '/std:c++17', '/O2', '/MD', '/W3', '/utf-8',
               "/I`"$core`"", "/I`"$eigenDir`"", "/I`"$ocvInc`"",
               "/Fe`"$t.exe`"", "`"$src`"") +
              @('/link', 'hccore.lib', "/LIBPATH:`"$ocvLib`"", 'opencv_world344.lib')
    $cmd = 'call "' + $vcvars + '" >nul 2>&1 && cd /d "' + $buildDir + '" && cl ' + ($cargs -join ' ')
    $out = cmd /c $cmd 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[BUILD FAIL] $t" -ForegroundColor Red
        $out | Select-Object -Last 20 | ForEach-Object { Write-Host "    $_" }
        $fail += $t
        continue
    }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $run = cmd /c "cd /d `"$buildDir`" && $t.exe" 2>&1
    $rc = $LASTEXITCODE
    $ms = $sw.ElapsedMilliseconds
    Write-Host "---- $t (exit=$rc, ${ms}ms)" -ForegroundColor Cyan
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
