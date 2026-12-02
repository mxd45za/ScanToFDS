@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
where python >nul 2>&1
if errorlevel 1 (
  echo Python was not found. Check that python is available from the terminal.
  pause
  exit /b 1
)
python "%~dp0scantofds.py" --check
set "CHECK_EXIT=%ERRORLEVEL%"
echo.
echo Windows environment check complete.
pause
exit /b %CHECK_EXIT%
