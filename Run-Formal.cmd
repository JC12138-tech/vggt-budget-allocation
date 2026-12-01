@echo off
cd /d "%~dp0"
set "TASK_MODE=%~1"
if not defined TASK_MODE set "TASK_MODE=check"
wsl -d Ubuntu --cd "%~dp0." -- env PYTHONPATH=.linux-deps:.data-deps /home/junchif/miniconda3/envs/learning3d/bin/python -u scripts/formal.py "%TASK_MODE%"
exit /b %errorlevel%
