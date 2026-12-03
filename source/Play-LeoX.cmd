@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not "%~1"=="" if /i not "%~1"=="pareto-residency" (
  echo Usage: Play-LeoX.cmd pareto-residency 1>&2
  exit /b 2
)
if not defined LEOX_GAME_DIR set "LEOX_GAME_DIR=%~dp0..\game"
if not exist "%LEOX_GAME_DIR%\game_scarlett_master.exe" (
  echo Set LEOX_GAME_DIR to your own dump folder containing game_scarlett_master.exe. 1>&2
  exit /b 2
)
set "runner=%~dp0leox-3d-rtx-pareto-residency.exe"
if not exist "%runner%" set "runner=%~dp0target\release\leox.exe"
if not exist "%runner%" (
  echo Extract the Windows release or run cargo build --release --locked -p leox. 1>&2
  exit /b 2
)
if not defined LEOX_AMBIENT_AIR set "LEOX_AMBIENT_AIR=1.5"
if not defined LEOX_CACHE_DIR set "LEOX_CACHE_DIR=%LOCALAPPDATA%\LeoX\cache-pareto"
if not defined LEOX_TEXTURE_NO_WAIT set "LEOX_TEXTURE_NO_WAIT=1"
if not defined LEOX_RELAY set "LEOX_RELAY=2"
if not defined LEOX_WIDE_BACK set "LEOX_WIDE_BACK=1"
if not defined LEOX_CARD_REHASH_RUNS set "LEOX_CARD_REHASH_RUNS=1"
if not defined LEOX_JOIN_COPIES set "LEOX_JOIN_COPIES=1"
if not defined LEOX_INDIRECT_WINDOW set "LEOX_INDIRECT_WINDOW=1"
if not defined LEOX_RELAY_COPY set "LEOX_RELAY_COPY=1"
if not defined LEOX_CARD_STEPS set "LEOX_CARD_STEPS=2"
if not defined LEOX_INDIRECT_BATCH set "LEOX_INDIRECT_BATCH=2"
if not defined LEOX_MAP_THREADS set "LEOX_MAP_THREADS=1"
if not defined LEOX_CARD_AWAKE set "LEOX_CARD_AWAKE=1"
if not defined LEOX_SHOW_AFTER set "LEOX_SHOW_AFTER=1"
if not defined LEOX_AMBIENT set "LEOX_AMBIENT=0.8"
if not defined LEOX_THIN set "LEOX_THIN=1"
if not defined LEOX_JOIN_PARTS set "LEOX_JOIN_PARTS=8"
if not defined LEOX_UPLOAD_AHEAD set "LEOX_UPLOAD_AHEAD=1"
if not defined LEOX_LEVELS_ON_DEMAND set "LEOX_LEVELS_ON_DEMAND=1"
if not defined LEOX_CARD_BUFFERS_MIN_KB set "LEOX_CARD_BUFFERS_MIN_KB=64"
if not defined LEOX_LOG if not defined RUST_LOG set "LEOX_LOG=warn"
"%runner%" run "%LEOX_GAME_DIR%\game_scarlett_master.exe" --console series-s --execute
exit /b %errorlevel%
