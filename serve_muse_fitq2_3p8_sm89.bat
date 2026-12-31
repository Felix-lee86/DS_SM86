@echo off
chcp 65001 >nul
rem Muse-Glimmer-1.5-30B-FITQ2-3.8bpw serve (RTX 4090 / sm_89, display on Intel iGPU)
rem Source: docs/USER_CASES.md case 1 (24GB main). Display is on the iGPU, so the
rem 4090 is compute-only (like headless) - the WDDM desktop compositor does not
rem occupy dGPU VRAM. Override paths with DS_MODEL_DIR / DS_DRAFTER_DIR / BIND.
setlocal
cd /d "%~dp0"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1

if not defined DS_MODEL_DIR set "DS_MODEL_DIR=%~dp0models\Muse-Glimmer-1.5-30B-FITQ2-3.8bpw"
if not defined DS_DRAFTER_DIR set "DS_DRAFTER_DIR=%~dp0models\Muse-Glimmer-1.5-30B-DFlash2-FITQ-t2"
rem Single listener: 0.0.0.0:8080 serves both 192.168.55.105:8080 and 127.0.0.1:8080
if not defined BIND set "BIND=0.0.0.0:8080"

rem 1) release binary: prefer the dual-arch build (ds-server-sm89.exe) when present,
rem    else ds-server.exe; build only if neither exists.
if exist "target\release\ds-server-sm89.exe" set "SERVER_EXE=target\release\ds-server-sm89.exe"
if not defined SERVER_EXE if exist "target\release\ds-server.exe" set "SERVER_EXE=target\release\ds-server.exe"
if not defined SERVER_EXE (
  echo [serve] no release binary - building dual-arch release...
  call build_release_dual.bat
  if errorlevel 1 (echo [serve] build failed & pause & exit /b 1)
  if exist "target\release\ds-server-sm89.exe" set "SERVER_EXE=target\release\ds-server-sm89.exe"
  if not defined SERVER_EXE set "SERVER_EXE=target\release\ds-server.exe"
)

rem 2) model / drafter (download if missing)
if not exist "%DS_MODEL_DIR%\fitq_manifest.json" (
  echo [serve] model missing - downloading to %DS_MODEL_DIR%
  python scripts\download_muse_fitq2_3p8.py --dir "%DS_MODEL_DIR%" --drafter-dir "%DS_DRAFTER_DIR%"
  if errorlevel 1 (echo [serve] model download failed & pause & exit /b 1)
)
if not exist "%DS_DRAFTER_DIR%\drafter.fitq" (
  echo [serve] drafter missing - downloading to %DS_DRAFTER_DIR%
  python scripts\download_muse_fitq2_3p8.py --dir "%DS_MODEL_DIR%" --drafter-dir "%DS_DRAFTER_DIR%"
  if errorlevel 1 (echo [serve] drafter download failed & pause & exit /b 1)
)

rem 3) cuBLAS: CUDA 13.x ships cublas64_13.dll, CUDA 12 ships cublas64_12.dll
if not defined DS_CUBLAS_PATH (
  if exist "D:\Program Files\Nvidia Cuda Toolkit 13.3\bin\x64\cublas64_13.dll" set "DS_CUBLAS_PATH=D:\Program Files\Nvidia Cuda Toolkit 13.3\bin\x64\cublas64_13.dll"
  if exist "D:\Program Files\Nvidia Cuda Toolkit 13.3\bin\cublas64_12.dll" set "DS_CUBLAS_PATH=D:\Program Files\Nvidia Cuda Toolkit 13.3\bin\cublas64_12.dll"
)

rem 4) case 1 env vars. With the iGPU display the 4090 keeps ~24 GiB free VRAM,
rem so context auto-selection picks the high end. If another engine holds VRAM,
rem the engine auto-downshifts by measured free VRAM - stop other engines first.
set CUDA_VISIBLE_DEVICES=0
set DS_SPEC_DECODE=1
set DS_REQUIRE_GPU=1
set DS_MAX_PROMPT_TOKENS=131072
set DS_MAX_BODY_MIB=64

echo [serve] bind=%BIND% model=%DS_MODEL_DIR% drafter=%DS_DRAFTER_DIR%
echo [serve] starting: %SERVER_EXE% --require-gpu --bind %BIND% --model-path "%DS_MODEL_DIR%" --drafter-path "%DS_DRAFTER_DIR%"
%SERVER_EXE% --require-gpu --bind %BIND% --model-path "%DS_MODEL_DIR%" --drafter-path "%DS_DRAFTER_DIR%"
echo [serve] exited with code %ERRORLEVEL%
pause
endlocal
