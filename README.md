# 🎯 Real-Time Object Detection — DETR + OpenCV

Detects objects (mouse, watch, cup, phone, bottle, person, and 90+ COCO classes) live from your webcam using Facebook's **DETR** model from Hugging Face.

---

## 📁 Project Structure

```
object-detection-app/
├── detect_webcam.py     ← Live webcam detection
├── detect_image.py      ← Single image detection
├── requirements.txt     ← Dependencies
└── README.md
```

---

## ⚙️ Setup on Kali Linux

### 1. Install system dependencies (Kali needs these for OpenCV + camera)
```bash
sudo apt update
sudo apt install -y python3-pip python3-venv libgl1-mesa-glx libglib2.0-0 v4l-utils
```

### 2. Check your webcam is detected
```bash
ls /dev/video*
# Should show /dev/video0 (or similar)

v4l2-ctl --list-devices
# Shows your camera name
```

### 3. Create a virtual environment (recommended)
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Python dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ First run downloads the DETR model (~160MB) from Hugging Face — needs internet once, then it's cached locally.

---

## 🚀 Run It

### Option A — Live Webcam Detection
```bash
python3 detect_webcam.py
```
- Opens a window showing your webcam feed
- Draws boxes + labels around detected objects in real-time
- Press **`q`** to quit

### Option B — Single Image Detection
```bash
python3 detect_image.py path/to/your/photo.jpg
```
- Saves result as `output_detected.jpg`
- Prints detected objects in terminal

---

## 🐛 Troubleshooting (Kali Linux Specific)

| Problem | Fix |
|---------|-----|
| `Could not open webcam` | Run `ls /dev/video*` — if empty, camera driver issue. Try `CAMERA_INDEX = 1` in script |
| Permission denied on camera | `sudo usermod -aG video $USER` then **reboot** |
| `ImportError: libGL.so.1` | `sudo apt install libgl1-mesa-glx` |
| Very slow detection | You're on CPU — normal. Increase `FRAME_SKIP` in script to 4 or 5 |
| Webcam window doesn't appear (VM/headless) | Make sure you're not in SSH/headless mode — needs a display |
| `No module named cv2` | Activate venv first: `source venv/bin/activate` |

---

## 🎛️ Customize

Open `detect_webcam.py` and tweak:

```python
CONFIDENCE_THRESHOLD = 0.7   # Lower = more detections (more false positives)
CAMERA_INDEX = 0              # Change if wrong camera opens
FRAME_SKIP = 2                 # Higher = faster but choppier video
```

---

## 🧠 What Can It Detect?

DETR is trained on the **COCO dataset** — 91 everyday object classes including:

```
person, cup, mouse, remote, cell phone, laptop, keyboard,
bottle, book, clock, scissors, chair, backpack, watch*,
tv, bowl, fork, knife, spoon, banana, apple, and more...
```

> *Note: "watch" isn't a native COCO class — DETR may label wristwatches as "clock" or leave them undetected depending on angle. Mouse, cup, phone, laptop etc. work great.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Detection Model | facebook/detr-resnet-50 |
| Model Hosting | Hugging Face |
| Camera/Video | OpenCV |
| Deep Learning | PyTorch |
| Language | Python 3.10+ |

---

## 📤 Pushing to GitHub

```bash
git init
git add .
git commit -m "Initial commit: Real-time object detection with DETR"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/object-detection-app.git
git push -u origin main
```

> 💡 Add a `.gitignore` for `venv/` and `__pycache__/` (included below)
