@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PY=python"
if exist "%USERPROFILE%\.conda\environments.txt" (
    for /f "usebackq delims=" %%E in ("%USERPROFILE%\.conda\environments.txt") do (
        if /i "%%~nxE"=="yolo-sky" if exist "%%E\python.exe" set "PY=%%E\python.exe"
    )
)
"%PY%" -B -X utf8 "%~dp0convert.py" %*
set "RESULT=%ERRORLEVEL%"
if not defined SKY_CONVERT_NO_PAUSE pause
exit /b %RESULT%
