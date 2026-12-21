# config.py
import os
from pathlib import Path


def _load_dotenv(env_path: Path) -> None:
    """Lightweight .env loader (no external dependency required)."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(Path(__file__).resolve().parent / ".env")

# ========================
# Telegram Alert Settings
# ========================
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
ENABLE_TELEGRAM = bool(BOT_TOKEN and CHAT_ID)
TELEGRAM_SEND_PHOTO = True
ALERT_COOLDOWN = 20  # Minimum seconds between consecutive Telegram alerts

# ========================
# Camera / Video Source
# ========================
# 0 = default webcam, or set CAMERA_URL in .env to an IP camera URL / video / image path
_raw_camera = os.getenv("CAMERA_URL", "0").strip()
CAMERA_URL = int(_raw_camera) if _raw_camera.isdigit() else _raw_camera

# ========================
# YOLOv8 Detection Thresholds
# ========================
FIRE_CONF_THRESHOLD = 0.55   # Confidence threshold for Fire (0.15 - 0.95)
SMOKE_CONF_THRESHOLD = 0.50  # Confidence threshold for Smoke (0.15 - 0.95)
IOU_THRESHOLD = 0.45         # NMS IoU threshold (0.10 - 0.90)
CONFIRM_FRAMES = 3           # Consecutive positive frames required before alerting
MIN_BOX_AREA = 500           # Minimum bounding-box area (px^2) to filter tiny noise

# ========================
# Audio Alert
# ========================
ENABLE_SOUND = True
