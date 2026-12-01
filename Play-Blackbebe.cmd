@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not "%~1"=="" if /i not "%~1"=="pareto-residency" (
  echo Usage: Play-Blackbebe.cmd pareto-residency 1>&2
  exit /b 2
)
if not exist "%BLACKBEBE_GAME_EXE%" (
  echo Set BLACKBEBE_GAME_EXE to the title's executable in your own dump folder. 1>&2
  exit /b 2
)
set "runner=%~dp0blackbebe-3d-rtx-pareto-residency.exe"
if not exist "%runner%" set "runner=%~dp0target\release\blackbebe.exe"
if not exist "%runner%" (
  echo Extract the Windows release or run cargo build --release --locked -p blackbebe. 1>&2
  exit /b 2
)
if not defined BLACKBEBE_AMBIENT_AIR set "BLACKBEBE_AMBIENT_AIR=1.5"
if not defined BLACKBEBE_CACHE_DIR set "BLACKBEBE_CACHE_DIR=%LOCALAPPDATA%\Blackbebe\cache-pareto"
if not defined BLACKBEBE_TEXTURE_NO_WAIT set "BLACKBEBE_TEXTURE_NO_WAIT=1"
if not defined BLACKBEBE_RELAY set "BLACKBEBE_RELAY=2"
if not defined BLACKBEBE_WIDE_BACK set "BLACKBEBE_WIDE_BACK=1"
if not defined BLACKBEBE_CARD_REHASH_RUNS set "BLACKBEBE_CARD_REHASH_RUNS=1"
if not defined BLACKBEBE_JOIN_COPIES set "BLACKBEBE_JOIN_COPIES=1"
if not defined BLACKBEBE_INDIRECT_WINDOW set "BLACKBEBE_INDIRECT_WINDOW=1"
if not defined BLACKBEBE_RELAY_COPY set "BLACKBEBE_RELAY_COPY=1"
if not defined BLACKBEBE_CARD_STEPS set "BLACKBEBE_CARD_STEPS=2"
if not defined BLACKBEBE_INDIRECT_BATCH set "BLACKBEBE_INDIRECT_BATCH=2"
if not defined BLACKBEBE_MAP_THREADS set "BLACKBEBE_MAP_THREADS=1"
if not defined BLACKBEBE_CARD_AWAKE set "BLACKBEBE_CARD_AWAKE=1"
if not defined BLACKBEBE_SHOW_AFTER set "BLACKBEBE_SHOW_AFTER=1"
if not defined BLACKBEBE_AMBIENT set "BLACKBEBE_AMBIENT=0.8"
if not defined BLACKBEBE_THIN set "BLACKBEBE_THIN=1"
if not defined BLACKBEBE_JOIN_PARTS set "BLACKBEBE_JOIN_PARTS=8"
if not defined BLACKBEBE_UPLOAD_AHEAD set "BLACKBEBE_UPLOAD_AHEAD=1"
if not defined BLACKBEBE_LEVELS_ON_DEMAND set "BLACKBEBE_LEVELS_ON_DEMAND=1"
if not defined BLACKBEBE_CARD_BUFFERS_MIN_KB set "BLACKBEBE_CARD_BUFFERS_MIN_KB=64"
if not defined BLACKBEBE_LOG if not defined RUST_LOG set "BLACKBEBE_LOG=warn"
"%runner%" run "%BLACKBEBE_GAME_EXE%" --console model-s --execute
exit /b %errorlevel%
