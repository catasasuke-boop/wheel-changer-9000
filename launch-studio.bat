@echo off
REM Wheel Studio launcher — runs the .ps1 with execution policy bypassed.
REM Just double-click this file.

setlocal
cd /d "%~dp0"

echo.
echo  Launching Wheel Studio...
echo  Folder: %~dp0
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch-studio.ps1"
set EXITCODE=%ERRORLEVEL%

echo.
echo  PowerShell exited with code %EXITCODE%.
echo  Press any key to close this window.
pause >nul

endlocal
