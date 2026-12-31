@echo off

REM Ensure the virtual environment is set up
python -m pip install --upgrade pip
pip install virtualenv

REM Create the virtual environment if it doesn't exist
if not exist ".venv" (
    python -m venv .venv
)

REM Activate the virtual environment
call .venv\Scripts\activate

REM Install dependencies from requirements.txt
pip install -r requirements.txt

REM Run the Python script
:loop
python GuiStart.py
echo Script crashed or exited. Restarting in 5 seconds...
timeout /t 5
goto loop

REM Clean up
deactivate
del tunnel_url.txt
