@echo off
rem Fallback launcher: same app as "TADPro.exe", but keeps a console window open
rem so that any error message is visible. Use this if the .exe does not open the app.
cd /d "%~dp0tadpole_behavior"
"%USERPROFILE%\.local\bin\uv.exe" run tadpole gui
if errorlevel 1 (
  echo.
  echo The app stopped with an error - see the messages above.
  pause
)
