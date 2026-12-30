@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined PHOTFDTD_PYTHON if exist "%USERPROFILE%\anaconda3\python.exe" set "PHOTFDTD_PYTHON=%USERPROFILE%\anaconda3\python.exe"
if not defined PHOTFDTD_PYTHON set "PHOTFDTD_PYTHON=python"
if defined PYTHONPATH (
    set "PYTHONPATH=%~dp0;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%~dp0"
)
"%PHOTFDTD_PYTHON%" %*
exit /b %errorlevel%
