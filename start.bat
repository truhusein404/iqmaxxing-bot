@echo off
setlocal
python -m iqbot %*
if errorlevel 1 (
    echo.
    pause
)
