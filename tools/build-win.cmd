@echo off
rem Thin wrapper: the real work is in build-win.ps1 (PowerShell).
rem   tools\build-win.cmd [buildDir] [arch] [target]
setlocal
set "SCRIPT=%~dp0build-win.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" -BuildDir "%~1" -Arch "%~2" %3
exit /b %errorlevel%
