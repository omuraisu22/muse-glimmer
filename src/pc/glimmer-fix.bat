@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
set PY="%~dp0bonsai\.venv\Scripts\python.exe"
:again
%PY% glimmer_fix.py
if %errorlevel%==4 (
  %PY% glimmer_rest.py
  if errorlevel 3 goto end
  goto again
)
if %errorlevel%==3 goto end
call glimmer-loop.bat
exit /b
:end
pause
