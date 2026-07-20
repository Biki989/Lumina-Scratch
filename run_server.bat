@echo off
title Lumina-Scratch Launcher
echo ==============================================================
echo              LUMINA-SCRATCH: CUSTOM LLM LAUNCHER
echo ==============================================================
echo.

:: Check if PyTorch model exists
if not exist "checkpoints\lumina_model.pt" (
    echo [WARNING] Trained model checkpoint not found inside checkpoints/ directory.
    echo Please make sure you have trained the model using:
    echo     python src/train.py
    echo.
    echo If you want to train it now, press any key to launch training. 
    echo Otherwise, close this window and run training first.
    echo.
    pause
    echo.
    echo [System] Launching training script...
    python src/train.py
    echo.
)

echo [System] Starting FastAPI Backend on http://127.0.0.1:8000 ...
echo [System] Opening frontend dashboard in your web browser...

:: Open the index.html directly in the default web browser
start "" "%CD%\frontend\index.html"

:: Run the FastAPI server in the foreground
python backend/main.py

pause
