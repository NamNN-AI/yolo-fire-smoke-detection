# Real-Time Fire & Smoke Detection System (YOLOv8)

![CI](https://github.com/duy12345-6789/yolo-fire-smoke-detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=ultralytics&logoColor=black)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A real-time desktop monitoring application built with **YOLOv8**, **PyTorch (CUDA)**, **OpenCV**, and **Tkinter** that detects **fire** and **smoke** from webcams, IP cameras (RTSP/HTTP), video files, or static images, complete with multi-frame false-alarm suppression and asynchronous **Telegram** photo alerts.

<p align="center">
  <img src="assets/demo_detection.jpg" alt="YOLOv8 Fire Detection Demo" width="760" />
</p>

## Key Features

- **GPU-Accelerated Real-Time Detection**: Runs custom-trained YOLOv8 (`best.pt`, classes `{0: smoke, 1: fire}`) at ~28 FPS (~36 ms/frame on an NVIDIA RTX 3050 6GB Laptop GPU) with automatic CPU fallback.
- **Live Threshold & Anti-False-Positive Tuning**:
  - Independent live sliders for **Fire Confidence** (`0.15–0.95`), **Smoke Confidence** (`0.15–0.95`), and **NMS IoU** (`0.10–0.90`).
  - **Consecutive-Frame Confirmation** (`1–15` frames) and **Minimum Bounding-Box Area** filtering to suppress transient false alarms.
  - Persistent user preferences saved cleanly to `user_settings.json`.
- **Live Input Source Switching**: Switch seamlessly between local webcam (`0`), local image/video files, and HTTP/RTSP IP cameras without restarting the application.
- **Asynchronous Telegram Alerting (`telegram_notifier.py`)**:
  - Sends annotated incident snapshots with HTML-formatted metadata (region count, max confidence, total pixel area, source, timestamp).
  - Includes configurable anti-spam cooldown, retry logic on transient network timeouts, built-in **Verify Bot** (`getMe`/`getChat`), and **Send Test Alert** controls.
- **Modern Dark Monitoring Dashboard**:
  - Aspect-ratio-preserving letterbox video viewport with HUD overlays, real-time fire/smoke telemetry cards, confirmation progress bar, live event log, and `F11` / `Esc` fullscreen toggle.
  - Cross-platform audio alerts (`winsound` on Windows, `afplay` on macOS).

## Project Structure

```text
yolo-fire-smoke-detection/
├── main.py                     # Dark dashboard GUI + multi-threaded YOLOv8 inference loop
├── config.py                   # Default thresholds & .env loader (zero hardcoded secrets)
├── telegram_notifier.py        # Telegram Bot API client with retry & credential verification
├── best.pt                     # Pretrained YOLOv8 weights (2 classes: smoke, fire)
├── assets/
│   ├── sample_fire.jpg         # Sample input image for offline testing
│   └── demo_detection.jpg      # Annotated detection output example
├── tests/
│   └── test_config_and_notifier.py
├── .env.example                # Environment variable template for Telegram credentials
├── requirements.txt
└── .github/workflows/ci.yml
```

## Quickstart

### 1. Create virtual environment & install dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# Optional (NVIDIA GPU): install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

### 2. Configure Telegram alerts (optional)

Copy `.env.example` to `.env` and set your credentials (kept out of Git via `.gitignore`):

```env
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
CAMERA_URL=0
```

You can also configure and test Telegram credentials directly inside the **Telegram** tab of the UI.

### 3. Run the application

```bash
# Default webcam (source 0)
python main.py

# Test offline on the included sample fire image (without sending Telegram alerts)
python main.py --source assets/sample_fire.jpg --no-telegram

# Stream from an IP camera with custom thresholds and Telegram enabled
python main.py --source "http://192.168.1.100:4747/video" --fire-conf 0.60 --confirm-frames 3 --telegram
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).
