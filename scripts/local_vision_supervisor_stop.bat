@echo off
REM ============================================================================
REM Apr 27 2026 — Clean stop for the vision supervisor + workers.
REM
REM Writes the kill-flag that every running _worker_loop.bat polls at the
REM top of each respawn iteration. Once the current worker python exits
REM (or finishes its claim) and the BAT comes back around to the loop
REM head, it sees the flag and exits cleanly, releasing the singleton
REM lock. This is the equivalent of a SIGTERM for the supervisor chain.
REM
REM Usage:
REM   "E:\auton dropshipper\backend\scripts\local_vision_supervisor_stop.bat"
REM
REM For an immediate hard-stop (does NOT wait for current claim to finish),
REM follow up with:
REM   taskkill /F /FI "WINDOWTITLE eq JEH-Worker*"
REM   taskkill /F /IM local_vision_worker.py 2>nul
REM ============================================================================

setlocal

set BACKEND_DIR=E:\auton dropshipper\backend
set TMPDIR=%BACKEND_DIR%\tmp
set STOP_FLAG=%TMPDIR%\vision_supervisor_stop.flag
set LOGDIR=%BACKEND_DIR%\logs

if not exist "%TMPDIR%" mkdir "%TMPDIR%"

echo stop > "%STOP_FLAG%"
echo [%date% %time%] STOP_FLAG written by stop helper >> "%LOGDIR%\supervisor.log"
echo Wrote stop flag: %STOP_FLAG%
echo Workers will exit at next loop iteration (within ~10s after current worker exits).
echo.
echo --- HARD KILL (immediate, recommended) ---
echo Running kill_vision_chain.ps1 to terminate any active worker chains now...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%BACKEND_DIR%\scripts\kill_vision_chain.ps1" 2>&1
echo.
echo Done. Vision pipeline is stopped.

endlocal
exit /b 0
