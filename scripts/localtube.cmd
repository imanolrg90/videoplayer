@echo off
setlocal
py -3.10 -c "import sys" >nul 2>&1
if not errorlevel 1 goto python310
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto python3
python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto pythonpath
echo No se encontro Python 3.10 o posterior. 1>&2
exit /b 1

:python310
start "" http://localhost:5010
py -3.10 "%~dp0..\localtube.py" %*
exit /b %errorlevel%

:python3
start "" http://localhost:5010
py -3 "%~dp0..\localtube.py" %*
exit /b %errorlevel%

:pythonpath
start "" http://localhost:5010
python "%~dp0..\localtube.py" %*
exit /b %errorlevel%
