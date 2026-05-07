@echo off
REM ============================================================================
REM Apr 27 2026 (v2) — Dual-Worker Vision Supervisor (master dispatcher).
REM
REM Spawns two worker loops in detached cmd windows and exits. Each loop
REM has its OWN per-role singleton lock (see _singleton_or_exit.py + the
REM check at the top of _worker_loop.bat) so a duplicate invocation of
REM this master (e.g. schtask /Run while the logon-trigger instance is
REM still up) cannot fan out into two competing worker chains. The second
REM master will spawn two _worker_loop.bat children which will
REM immediately exit because the singleton lock is held.
REM
REM Worker A (rtx5070ti-A) hosts the Qwen-VL-3B sidecar on 127.0.0.1:7873.
REM Worker B (rtx5070ti-B) routes its gray-zone classifications to A's
REM sidecar instead of double-loading the 2.25 GB model. Both workers
REM share a file-lock GPU mutex around FLUX so only one runs FLUX at a
REM time (FLUX needs ~10 GB of the 16 GB card).
REM
REM USAGE (via Windows Scheduled Task "JEHVisionSupervisor"):
REM   schtasks /Run /TN JEHVisionSupervisor
REM
REM Stop (clean — releases singletons within ~10s):
REM   "E:\auton dropshipper\backend\scripts\local_vision_supervisor_stop.bat"
REM
REM Stop (hard, immediate):
REM   schtasks /End /TN JEHVisionSupervisor
REM   taskkill /F /FI "WINDOWTITLE eq JEH-Worker*"
REM ============================================================================

setlocal

set BACKEND_DIR=E:\auton dropshipper\backend
set LOGDIR=%BACKEND_DIR%\logs
set TMPDIR=%BACKEND_DIR%\tmp
set STOP_FLAG=%TMPDIR%\vision_supervisor_stop.flag
set LOCKDIR=%TMPDIR%\vision_singletons
set SCRIPT_DIR=%BACKEND_DIR%\scripts

REM May 6 2026 — Florence-2 output QA gate. Catches swiss-cheese / collage /
REM lifestyle outputs that pass pixel-only checks but get described by VLM
REM as "digital art / illustration / outline of mountain". Reject veers
REM workers to skip_original (watermarked supplier fallback). Costs ~3-5s
REM per render at fp16 on RTX 5070 Ti. Toggle "false" to disable if needed.
set LOCAL_VISION_FLORENCE_OUTPUT_GATE=true
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist "%TMPDIR%" mkdir "%TMPDIR%"
if not exist "%LOCKDIR%" mkdir "%LOCKDIR%"

REM Apr 27 2026 v3 — MASTER singleton: kill any leftover vision worker
REM chains at startup. This prevents the symptom seen today (00:09 logon
REM master + 07:47 manual /Run master both alive, each spawning A+B = 4
REM worker chains, OOM). Use the dedicated kill script which uses
REM CIM/WMI to match by command line (reliable on Windows).
echo [%date% %time%] Master start — pre-killing any leftover vision children via kill_vision_chain.ps1 >> "%LOGDIR%\supervisor.log"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%\kill_vision_chain.ps1" >> "%LOGDIR%\supervisor.log" 2>&1

REM Brief settle so the OS releases file-locks held by the killed processes.
timeout /T 3 /NOBREAK >nul 2>&1

REM Stale singleton-lock cleanup (msvcrt.locking releases on process exit,
REM but we explicitly remove the .pid files to avoid confusion in logs).
del /F /Q "%LOCKDIR%\*.pid" >nul 2>&1

echo [%date% %time%] Master supervisor starting dual workers >> "%LOGDIR%\supervisor.log"

REM Clear stop-flag so a fresh /Run actually runs. The stop helper writes
REM this flag to make running loops bail out at their next iteration; we
REM remove it on master startup so new loops aren't immediately killed.
if exist "%STOP_FLAG%" (
    del /F /Q "%STOP_FLAG%" >nul 2>&1
    echo [%date% %time%] Cleared stale stop flag at startup >> "%LOGDIR%\supervisor.log"
)

REM Stale FLUX-lock cleanup — Windows file locks can leak after a hard kill.
REM Delete a leftover lock older than 5 minutes so the next FLUX call doesn't
REM block forever waiting on a dead worker's lease.
if exist "%BACKEND_DIR%\tmp\local-vision-worker\flux_gpu.lock" (
    forfiles /P "%BACKEND_DIR%\tmp\local-vision-worker" /M "flux_gpu.lock" /D -0 /C "cmd /c if @fdate LSS %date% del @path" 2>nul
)

set SCRIPT_DIR=%BACKEND_DIR%\scripts

REM Detach both worker loops. Each one is its own infinite respawn loop,
REM gated by its own per-role singleton (vision_worker_A / vision_worker_B).
REM A duplicate master invocation will fire two more start commands, but
REM the singleton check inside _worker_loop.bat will make the duplicate
REM loops exit 0 immediately without ever spawning a worker python.
start "JEH-Worker-A" /MIN "%SCRIPT_DIR%\_worker_loop.bat" A
start "JEH-Worker-B" /MIN "%SCRIPT_DIR%\_worker_loop.bat" B

echo [%date% %time%] Spawned worker A + worker B (detached, singleton-gated) >> "%LOGDIR%\supervisor.log"

REM Master exits here — children survive on their own. The schtask sees
REM exit 0 and stops trying to "keep" the master alive (which would race
REM against child spawning anyway).
endlocal
exit /b 0
