@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" set "PATH=%CD%\.venv\Scripts;%PATH%"
set "DST=run80-%RANDOM%-%RANDOM%"
python -u -m evaluation.evaluate80 "%DST%" || exit /b 1
python -m evaluation.grade80 "%DST%"
