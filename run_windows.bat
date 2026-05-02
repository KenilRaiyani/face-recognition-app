@echo off
echo ============================================
echo   Face Recognition App - Setup & Launch
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo [1/3] Installing dependencies...
pip install -r requirements.txt --quiet

echo [2/3] Verifying opencv-contrib (LBPH recognizer)...
python -c "import cv2; cv2.face.LBPHFaceRecognizer_create(); print('OK')" 2>nul
if errorlevel 1 (
    echo Installing opencv-contrib-python...
    pip install opencv-contrib-python --quiet
)

echo [3/3] Launching Face Recognition App...
echo.
python face_app.py
pause
