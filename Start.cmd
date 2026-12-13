@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
if not exist ".venv\v3-ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
  echo ready > ".venv\v3-ready"
)
".venv\Scripts\python.exe" start.py
if not errorlevel 1 exit /b 0
:failed
echo Check Python 3.12, the internet connection and ports 8112 and 8512.
pause
exit /b 1
