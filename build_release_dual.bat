@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d D:\study\ai\DS_SM86
set DS_CUDA_ARCH=
cargo build --release -p ds-server
if not errorlevel 1 goto done
echo [build] ds-server.exe may be locked (engine running) - building to alternate target dir...
set CARGO_TARGET_DIR=target\release-alt
cargo build --release -p ds-server
if errorlevel 1 (echo [build] alternate build failed & exit /b 1)
copy /Y target\release-alt\release\ds-server.exe target\release\ds-server-sm89.exe
echo [build] wrote target\release\ds-server-sm89.exe
:done
echo BUILD_EXIT=%ERRORLEVEL%
