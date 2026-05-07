@echo off
REM Double-fork wrapper: spawns supervisor in a detached cmd lineage so it
REM survives the parent terminal closing. Use this from any shell:
REM   E:\auton dropshipper\backend\scripts\local_vision_supervisor_detach.bat
REM This .bat itself exits immediately; the supervisor it spawned runs forever
REM (until taskkill or reboot). Stop with:
REM   taskkill /F /FI "WINDOWTITLE eq JEH-VisionSupervisor*"
start "JEH-VisionSupervisor" /MIN cmd /c "E:\auton dropshipper\backend\scripts\local_vision_supervisor.bat"
exit /b 0
