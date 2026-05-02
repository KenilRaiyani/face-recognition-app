#!/bin/bash
echo "============================================"
echo "  Face Recognition App - Setup & Launch"
echo "============================================"
echo

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "[ERROR] python3 not found. Install Python 3.8+ first."
    exit 1
fi

echo "[1/3] Installing dependencies..."
pip3 install -r requirements.txt --quiet

echo "[2/3] Verifying opencv-contrib (LBPH recognizer)..."
python3 -c "import cv2; cv2.face.LBPHFaceRecognizer_create(); print('OK')" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing opencv-contrib-python..."
    pip3 install opencv-contrib-python --quiet
fi

echo "[3/3] Launching Face Recognition App..."
echo
python3 face_app.py
