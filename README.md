# Face Recognition App

A desktop app that uses your webcam to recognise faces in real time. Built with Python, OpenCV, and Tkinter.


---

## Screenshots

<img width="1847" height="1012" alt="image" src="https://github.com/user-attachments/assets/0b3b1db2-eaff-4320-bace-6c5e4ffa6a40" />
<img width="1742" height="896" alt="image" src="https://github.com/user-attachments/assets/4277c7f8-77b5-44b3-819a-1a38d861e887" />


---

## Features

- **Live detection** — finds faces instantly through your webcam using Haar Cascades
- **Recognition with confidence scores** — matches known people by name and shows how sure it is
- **Auto-learning** — spots an unfamiliar face and asks you to name them on the spot
- **Persistent storage** — trained faces survive restarts, no re-training needed
- **Simple management** — add or remove people from inside the app

---

## Requirements

- Python 3.8+
- A webcam

---

## Getting Started

**Windows**

**macOS / Linux**
```bash
chmod +x run_mac_linux.sh
./run_mac_linux.sh
```

**Manual**
```bash
pip install -r requirements.txt
python face_app.py
```

> **Heads up:** You need `opencv-contrib-python`, not just `opencv-python`. The LBPH recogniser lives in the contrib package.

---

## How to Use

1. Hit **▶ START** to open the webcam
2. Point it at a face — it'll try to match it against known people
3. If it doesn't recognise someone, a dialog pops up asking for their name
4. Hold still for ~2 seconds while 40 frames are captured
5. That person is now recognised in every future session

**Managing your face database:**
- **＋ ADD NEW FACE** — manually kick off a new capture
- **✕ REMOVE SELECTED** — highlight a name in the list and delete them

---

## Files the App Creates

| File | What it stores |
|---|---|
| `faces_db.pkl` | Name → ID mapping |
| `raw_faces.pkl` | Raw face images for retraining |
| `face_model.yml` | The trained LBPH model |

To start fresh, just delete all three.

---

## Tuning

Two constants at the top of `face_app.py` worth knowing about:

```python
self.CAPTURE_TARGET = 40   # how many frames to capture per person (more = more accurate)
THRESHOLD = 85             # confidence cutoff (lower = stricter matching)
```

---

## How It Works

Webcam frame
│
▼
Haar Cascade  →  finds face bounding boxes
│
▼
LBPH Recogniser  →  predicts label + confidence
│
├── confidence < 85  →  show name ✓
└── confidence ≥ 85  →  "Unknown" → prompt to add


LBPH (Local Binary Pattern Histograms) is a lightweight algorithm that works well with small datasets — 40+ images per person is enough — and runs in real time without needing a GPU.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `cv2.face not found` | `pip install opencv-contrib-python` |
| Camera won't open | Close anything else using the camera; try `VideoCapture(1)` |
| Poor recognition | Capture in good lighting; use ADD NEW FACE to add more samples |
| App feels slow | Drop the frame resolution in `_video_loop` |
