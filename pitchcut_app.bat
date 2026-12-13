@echo off
rem ソースから動かすとき用。.venv を作ってから使う(README 参照)
cd /d "%~dp0"
".venv\Scripts\python.exe" pitchcut_app.py %*
