@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
"%~dp0bonsai\.venv\Scripts\python.exe" glimmer_fix.py
call glimmer-loop.bat
