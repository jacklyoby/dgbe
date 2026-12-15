@echo off
setlocal
set "PYTHONUTF8=1"
if "%~1"=="" goto help
python -B -u "%~dp0run_experiment.py" %*
exit /b %errorlevel%
:help
python -B "%~dp0run_experiment.py" --help
exit /b %errorlevel%
