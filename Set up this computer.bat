@echo off
rem Installs or checks everything TADPro needs (see setup.ps1). Safe to run again.
powershell -ExecutionPolicy Bypass -NoProfile -File "%~dp0setup.ps1" %*
echo.
pause
