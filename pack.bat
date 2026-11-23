@echo off
rem Pakuje .docx/.json z folderu do jednego .txt. Uzycie: pack.bat "C:\folder" [--typ docx^|json^|oba] [--ladny-json]
setlocal
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0scripts\pack_files.py" %*
