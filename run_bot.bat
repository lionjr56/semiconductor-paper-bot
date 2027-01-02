@echo off
cd /d "%~dp0"
if exist .venv\installed.txt goto run
echo First-time setup. This can take several minutes. Keep this window open.
py -3.13 -m venv .venv 2>nul || py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv
if errorlevel 1 goto nopython
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install sentence-transformers google-genai gradio numpy
if errorlevel 1 goto failed
echo ok> .venv\installed.txt
:run
.venv\Scripts\python app.py
pause
exit /b
:nopython
echo Python 3.11 to 3.13 was not found. Install it from python.org and run this again.
pause
exit /b 1
:failed
echo Setup failed. Please copy the messages above and ask for help.
pause
exit /b 1
