@echo off
rem Back up the project folder (results, the results database, experiments, trained models, the git history)
rem to the backup drive: the folder named in backup_target.txt, else D:\TADPro backup.
rem Only new or changed files are copied; nothing in the backup is ever deleted. Videos and the Python environment
rem are left out. Nothing leaves this computer. TADPro does the same by itself once a day while it is open ("Back up now"
rem on its Home page makes one right away).
cd /d "%~dp0tadpole_behavior"
set UV_NO_SYNC=1
"%USERPROFILE%\.local\bin\uv.exe" run tadpole backup %*
pause
