import argparse
import html
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import BooleanVar, DoubleVar, IntVar, StringVar, filedialog, ttk

import cv2
import torch
from PIL import Image, ImageTk
from ultralytics import YOLO

import config
import telegram_notifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALERTS_DIR = os.path.join(BASE_DIR, "alerts")
LOG_PATH = os.path.join(BASE_DIR, "server.log")
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
SETTINGS_PATH = os.path.join(BASE_DIR, "user_settings.json")

os.makedirs(ALERTS_DIR, exist_ok=True)

# Logging UTF-8 chuẩn cho tiếng Việt
_file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
_file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
logger = logging.getLogger("yolo_fire")
logger.setLevel(logging.INFO)
logger.handlers.clear()
logger.addHandler(_file_handler)

# Bảng màu Dark Dashboard (Slate)
BG_DARK = "#0f172a"
BG_PANEL = "#1e293b"
BG_CARD = "#162033"
BG_INPUT = "#0b1220"
BORDER = "#334155"
TEXT_MAIN = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_BLUE = "#3b82f6"
ACCENT_BLUE_HOVER = "#2563eb"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
ACCENT_CYAN = "#06b6d4"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def default_settings() -> dict:
    return {
        "source": getattr(config, "CAMERA_URL", 0),
        "fire_conf": float(getattr(config, "FIRE_CONF_THRESHOLD", 0.55)),
        "smoke_conf": float(getattr(config, "SMOKE_CONF_THRESHOLD", 0.50)),
        "iou": float(getattr(config, "IOU_THRESHOLD", 0.45)),
        "confirm_frames": int(getattr(config, "CONFIRM_FRAMES", 3)),
        "min_box_area": int(getattr(config, "MIN_BOX_AREA", 500)),
        "enable_sound": bool(getattr(config, "ENABLE_SOUND", True)),
        "enable_telegram": bool(getattr(config, "ENABLE_TELEGRAM", True)),
        "telegram_send_photo": bool(getattr(config, "TELEGRAM_SEND_PHOTO", True)),
        "alert_cooldown": int(getattr(config, "ALERT_COOLDOWN", 20)),
        "bot_token": str(getattr(config, "BOT_TOKEN", "")),
        "chat_id": str(getattr(config, "CHAT_ID", "")),
    }


def load_settings() -> dict:
    cfg = default_settings()
    if os.path.isfile(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                for key in cfg:
                    if key in saved:
                        cfg[key] = saved[key]
        except Exception as e:
            logger.warning(f"Không đọc được user_settings.json, dùng mặc định: {e}")
    return cfg


def save_settings(data: dict) -> None:
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(description="Hệ thống giám sát cháy & khói bằng YOLOv8")
    parser.add_argument(
        "--source",
        default=None,
        help="Nguồn đầu vào (vd: 0 cho webcam, đường dẫn ảnh/video, hoặc URL IP camera)",
    )
    parser.add_argument("--fire-conf", type=float, default=None, help="Ngưỡng tin cậy Lửa (0.15-0.95)")
    parser.add_argument("--smoke-conf", type=float, default=None, help="Ngưỡng tin cậy Khói (0.15-0.95)")
    parser.add_argument("--conf", type=float, default=None, help="Đặt chung ngưỡng tin cậy cho cả Lửa và Khói")
    parser.add_argument("--iou", type=float, default=None, help="Ngưỡng IoU NMS (0.10-0.90)")
    parser.add_argument("--confirm-frames", type=int, default=None, help="Số frame liên tiếp xác nhận báo động")
    parser.add_argument("--telegram", dest="telegram", action="store_true", help="Bật gửi Telegram")
    parser.add_argument("--no-telegram", dest="telegram", action="store_false", help="Tắt gửi Telegram")
    parser.set_defaults(telegram=None)
    return parser.parse_args()


def resolve_source(raw_source):
    if raw_source is None:
        return 0
    if isinstance(raw_source, int):
        return raw_source
    text = str(raw_source).strip()
    if text == "":
        return 0
    if text.isdigit():
        return int(text)
    return text


def is_image_source(source) -> bool:
    return (
        isinstance(source, str)
        and os.path.isfile(source)
        and os.path.splitext(source)[1].lower() in IMAGE_EXTENSIONS
    )


def open_capture(source):
    if isinstance(source, int) and sys.platform == "win32":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


def play_alert_sound():
    def _beep():
        try:
            if sys.platform == "win32":
                import winsound

                winsound.Beep(1100, 260)
                time.sleep(0.06)
                winsound.Beep(1400, 260)
            elif sys.platform == "darwin":
                subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], check=False)
            else:
                print("\a", end="", flush=True)
        except Exception as e:
            logger.warning(f"Không phát được âm thanh cảnh báo: {e}")

    threading.Thread(target=_beep, daemon=True).start()


def draw_label_box(frame, x1, y1, x2, y2, tag: str, color):
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.58
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(tag, font, scale, thickness)
    top = max(0, y1 - th - baseline - 6)
    cv2.rectangle(frame, (x1, top), (min(frame.shape[1] - 1, x1 + tw + 10), top + th + baseline + 6), color, -1)
    cv2.putText(frame, tag, (x1 + 5, top + th + 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_hud(frame, fps: float, streak: int, confirm_frames: int, status_ascii: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    hud_text = f"{ts}  |  {fps:4.1f} FPS"
    if streak > 0:
        hud_text += f"  |  {status_ascii} ({streak}/{confirm_frames})"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    (tw, th), baseline = cv2.getTextSize(hud_text, font, scale, 1)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (24 + tw, 24 + th + baseline), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    txt_color = (80, 110, 255) if streak >= confirm_frames else (240, 244, 248)
    cv2.putText(frame, hud_text, (17, 17 + th), font, scale, txt_color, 1, cv2.LINE_AA)


def fit_frame_letterbox(frame, target_w: int, target_h: int):
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = cv2.copyMakeBorder(
        resized,
        (target_h - nh) // 2,
        target_h - nh - (target_h - nh) // 2,
        (target_w - nw) // 2,
        target_w - nw - (target_w - nw) // 2,
        cv2.BORDER_CONSTANT,
        value=(11, 18, 32),
    )
    return canvas


def format_source_display(source) -> str:
    if isinstance(source, int):
        return f"Webcam ({source})"
    s = str(source)
    if len(s) > 42:
        return "..." + s[-39:]
    return s


def main():
    args = parse_args()
    settings = load_settings()

    if args.source is not None:
        settings["source"] = resolve_source(args.source)
    else:
        settings["source"] = resolve_source(settings["source"])

    if args.conf is not None:
        settings["fire_conf"] = max(0.15, min(0.95, float(args.conf)))
        settings["smoke_conf"] = max(0.15, min(0.95, float(args.conf)))
    if args.fire_conf is not None:
        settings["fire_conf"] = max(0.15, min(0.95, float(args.fire_conf)))
    if args.smoke_conf is not None:
        settings["smoke_conf"] = max(0.15, min(0.95, float(args.smoke_conf)))
    if args.iou is not None:
        settings["iou"] = max(0.10, min(0.90, float(args.iou)))
    if args.confirm_frames is not None:
        settings["confirm_frames"] = max(1, min(15, int(args.confirm_frames)))
    if args.telegram is not None:
        settings["enable_telegram"] = bool(args.telegram)

    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    short_device = device_name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")

    logger.info(f"Khởi động YOLO Fire Detection trên {device_name}, nguồn={settings['source']}")
    model = YOLO(MODEL_PATH)

    ui_queue: "queue.Queue[tuple]" = queue.Queue()

    def push_log(message: str, level: str = "INFO"):
        ts = datetime.now().strftime("%H:%M:%S")
        ui_queue.put(("log", f"[{ts}] {message}", level))
        if level == "ERROR":
            logger.error(message)
        elif level == "WARN":
            logger.warning(message)
        else:
            logger.info(message)

    def set_tg_status(text: str, color: str = TEXT_MUTED):
        ui_queue.put(("tg_status", text, color))

    # Trạng thái dùng chung giữa luồng AI và luồng giao diện
    state_lock = threading.Lock()
    state = {
        "running": True,
        "system_active": True,
        "active_source": settings["source"],
        "pending_source": settings["source"],
        "source_changed": True,
        "camera_ok": False,
        "camera_error": "Đang mở nguồn camera...",
        "fire_conf": settings["fire_conf"],
        "smoke_conf": settings["smoke_conf"],
        "iou": settings["iou"],
        "confirm_frames": settings["confirm_frames"],
        "min_box_area": settings["min_box_area"],
        "enable_sound": settings["enable_sound"],
        "enable_telegram": settings["enable_telegram"],
        "telegram_send_photo": settings["telegram_send_photo"],
        "alert_cooldown": settings["alert_cooldown"],
        "bot_token": settings["bot_token"],
        "chat_id": settings["chat_id"],
        "status": "An toàn",
        "streak": 0,
        "fire_count": 0,
        "smoke_count": 0,
        "fire_area": 0,
        "smoke_area": 0,
        "fire_max_conf": 0.0,
        "smoke_max_conf": 0.0,
        "fps": 0.0,
        "alerts_sent": 0,
        "last_alert_time": 0.0,
        "latest_frame": None,
        "latest_raw_frame": None,
    }

    # ========================
    # Khởi tạo giao diện Tkinter Dark Dashboard
    # ========================
    root = tk.Tk()
    root.title("Hệ thống giám sát cháy & khói - YOLOv8")
    root.geometry("1240x740")
    root.minsize(1060, 660)
    root.configure(bg=BG_DARK)

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Dark.TNotebook", background=BG_PANEL, borderwidth=0)
    style.configure(
        "Dark.TNotebook.Tab",
        background=BG_CARD,
        foreground=TEXT_MUTED,
        padding=(12, 7),
        font=("Segoe UI", 9, "bold"),
        borderwidth=0,
    )
    style.map(
        "Dark.TNotebook.Tab",
        background=[("selected", ACCENT_BLUE)],
        foreground=[("selected", TEXT_MAIN)],
    )
    style.configure(
        "Alert.Horizontal.TProgressbar",
        troughcolor=BG_INPUT,
        background=ACCENT_RED,
        bordercolor=BORDER,
        lightcolor=ACCENT_RED,
        darkcolor=ACCENT_RED,
        thickness=10,
    )
    style.configure(
        "Dark.Horizontal.TScale",
        background=BG_PANEL,
        troughcolor=BG_INPUT,
        sliderthickness=14,
    )

    is_fullscreen = False

    def toggle_fullscreen(event=None):
        nonlocal is_fullscreen
        is_fullscreen = not is_fullscreen
        root.attributes("-fullscreen", is_fullscreen)

    def exit_fullscreen(event=None):
        nonlocal is_fullscreen
        if is_fullscreen:
            is_fullscreen = False
            root.attributes("-fullscreen", False)

    root.bind("<F11>", toggle_fullscreen)
    root.bind("<Escape>", exit_fullscreen)

    # --- Header Bar ---
    header = tk.Frame(root, bg=BG_PANEL, height=56, highlightbackground=BORDER, highlightthickness=1)
    header.pack(fill=tk.X, padx=12, pady=(10, 6))
    header.pack_propagate(False)

    title_box = tk.Frame(header, bg=BG_PANEL)
    title_box.pack(side=tk.LEFT, padx=14)
    tk.Label(
        title_box,
        text="YOLO FIRE & SMOKE MONITOR",
        font=("Segoe UI", 13, "bold"),
        bg=BG_PANEL,
        fg=TEXT_MAIN,
    ).pack(anchor="w")
    source_subtitle = tk.Label(
        title_box,
        text=f"Thiết bị: {short_device}  •  Nguồn: {format_source_display(settings['source'])}",
        font=("Segoe UI", 9),
        bg=BG_PANEL,
        fg=TEXT_MUTED,
    )
    source_subtitle.pack(anchor="w")

    right_header = tk.Frame(header, bg=BG_PANEL)
    right_header.pack(side=tk.RIGHT, padx=12)

    status_pill = tk.Label(
        right_header,
        text="● AN TOÀN",
        font=("Segoe UI", 10, "bold"),
        bg="#14532d",
        fg="#86efac",
        padx=12,
        pady=5,
    )
    status_pill.pack(side=tk.LEFT, padx=(0, 10))

    fps_badge = tk.Label(
        right_header,
        text="0.0 FPS",
        font=("Consolas", 10, "bold"),
        bg=BG_CARD,
        fg=ACCENT_CYAN,
        padx=10,
        pady=5,
    )
    fps_badge.pack(side=tk.LEFT, padx=(0, 10))

    clock_label = tk.Label(
        right_header,
        text="--:--:--",
        font=("Consolas", 10),
        bg=BG_PANEL,
        fg=TEXT_MUTED,
    )
    clock_label.pack(side=tk.LEFT, padx=(0, 10))

    tk.Button(
        right_header,
        text="F11",
        command=toggle_fullscreen,
        font=("Segoe UI", 9, "bold"),
        bg=BG_CARD,
        fg=TEXT_MAIN,
        activebackground=BORDER,
        activeforeground=TEXT_MAIN,
        relief=tk.FLAT,
        padx=10,
        pady=4,
        cursor="hand2",
    ).pack(side=tk.LEFT)

    # --- Main Content (2 cột) ---
    body = tk.Frame(root, bg=BG_DARK)
    body.pack(fill=tk.BOTH, expand=True, padx=12, pady=(2, 10))

    # Cột trái: Video + Thanh nguồn & điều khiển
    left_col = tk.Frame(body, bg=BG_DARK)
    left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

    VIDEO_W, VIDEO_H = 800, 480
    video_border = tk.Frame(
        left_col,
        bg=BG_INPUT,
        highlightbackground=BORDER,
        highlightthickness=3,
    )
    video_border.pack(fill=tk.BOTH, expand=True)

    video_label = tk.Label(
        video_border,
        text="Đang khởi tạo mô hình YOLOv8 & camera...",
        font=("Segoe UI", 12),
        bg=BG_INPUT,
        fg=TEXT_MUTED,
    )
    video_label.pack(fill=tk.BOTH, expand=True)

    # Thanh điều khiển nguồn & thao tác nhanh
    toolbar = tk.Frame(left_col, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
    toolbar.pack(fill=tk.X, pady=(8, 0))

    row_src = tk.Frame(toolbar, bg=BG_PANEL)
    row_src.pack(fill=tk.X, padx=10, pady=(8, 4))

    tk.Label(row_src, text="Nguồn:", font=("Segoe UI", 9, "bold"), bg=BG_PANEL, fg=TEXT_MUTED).pack(
        side=tk.LEFT, padx=(0, 6)
    )

    url_var = StringVar(value=str(settings["source"]))

    def switch_source(new_src):
        resolved = resolve_source(new_src)
        url_var.set(str(resolved))
        with state_lock:
            state["pending_source"] = resolved
            state["source_changed"] = True
            state["camera_ok"] = False
            state["camera_error"] = f"Đang kết nối tới {format_source_display(resolved)}..."
        source_subtitle.config(text=f"Thiết bị: {short_device}  •  Nguồn: {format_source_display(resolved)}")
        push_log(f"Chuyển nguồn đầu vào sang: {resolved}")

    def pick_media_file():
        path = filedialog.askopenfilename(
            title="Chọn ảnh hoặc video kiểm thử cháy/khói",
            initialdir=ALERTS_DIR,
            filetypes=[
                ("Ảnh & Video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"),
                ("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("Video", "*.mp4 *.avi *.mov *.mkv"),
                ("Tất cả tệp", "*.*"),
            ],
        )
        if path:
            switch_source(path)

    def make_btn(parent, text, cmd, bg=BG_CARD, fg=TEXT_MAIN, width=None):
        btn = tk.Button(
            parent,
            text=text,
            command=cmd,
            font=("Segoe UI", 9, "bold"),
            bg=bg,
            fg=fg,
            activebackground=BORDER,
            activeforeground=TEXT_MAIN,
            relief=tk.FLAT,
            padx=10,
            pady=5,
            cursor="hand2",
        )
        if width:
            btn.configure(width=width)
        return btn

    make_btn(row_src, "Webcam 0", lambda: switch_source(0), bg="#1d4ed8").pack(side=tk.LEFT, padx=(0, 6))
    make_btn(row_src, "Chọn ảnh / video...", pick_media_file).pack(side=tk.LEFT, padx=(0, 8))

    url_entry = tk.Entry(
        row_src,
        textvariable=url_var,
        font=("Consolas", 9),
        bg=BG_INPUT,
        fg=TEXT_MAIN,
        insertbackground=TEXT_MAIN,
        relief=tk.FLAT,
        highlightthickness=1,
        highlightbackground=BORDER,
    )
    url_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 6))
    url_entry.bind("<Return>", lambda _e: switch_source(url_var.get()))

    make_btn(row_src, "Kết nối", lambda: switch_source(url_var.get()), bg=ACCENT_BLUE).pack(side=tk.LEFT)

    row_act = tk.Frame(toolbar, bg=BG_PANEL)
    row_act.pack(fill=tk.X, padx=10, pady=(4, 8))

    toggle_btn_var = StringVar(value="Tạm dừng nhận diện")

    def toggle_system():
        with state_lock:
            state["system_active"] = not state["system_active"]
            active = state["system_active"]
        toggle_btn_var.set("Tạm dừng nhận diện" if active else "Tiếp tục nhận diện")
        toggle_btn.configure(bg=ACCENT_AMBER if not active else "#0f766e")
        push_log("Đã tiếp tục nhận diện." if active else "Đã tạm dừng nhận diện.")

    toggle_btn = tk.Button(
        row_act,
        textvariable=toggle_btn_var,
        command=toggle_system,
        font=("Segoe UI", 9, "bold"),
        bg="#0f766e",
        fg=TEXT_MAIN,
        activebackground=BORDER,
        activeforeground=TEXT_MAIN,
        relief=tk.FLAT,
        padx=12,
        pady=5,
        cursor="hand2",
    )
    toggle_btn.pack(side=tk.LEFT, padx=(0, 6))

    def save_snapshot():
        with state_lock:
            frame = None if state["latest_frame"] is None else state["latest_frame"].copy()
        if frame is None:
            push_log("Chưa có khung hình để chụp ảnh.", "WARN")
            return
        snap_path = os.path.join(ALERTS_DIR, f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        cv2.imwrite(snap_path, frame)
        push_log(f"Đã lưu ảnh chụp: {os.path.basename(snap_path)}")

    def open_alerts_folder():
        try:
            if sys.platform == "win32":
                os.startfile(ALERTS_DIR)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", ALERTS_DIR])
            else:
                subprocess.Popen(["xdg-open", ALERTS_DIR])
        except Exception as e:
            push_log(f"Không mở được thư mục alerts: {e}", "ERROR")

    make_btn(row_act, "Chụp ảnh ngay", save_snapshot).pack(side=tk.LEFT, padx=(0, 6))
    make_btn(row_act, "Mở thư mục alerts", open_alerts_folder).pack(side=tk.LEFT, padx=(0, 6))

    def on_close():
        with state_lock:
            state["running"] = False
        root.destroy()

    make_btn(row_act, "Thoát", on_close, bg="#b91c1c").pack(side=tk.RIGHT)

    # --- Cột phải: Sidebar (Thống kê + 3 Tab) ---
    right_col = tk.Frame(body, bg=BG_DARK, width=390)
    right_col.pack(side=tk.RIGHT, fill=tk.Y)
    right_col.pack_propagate(False)

    # Card Thống kê thời gian thực
    stats_card = tk.Frame(right_col, bg=BG_PANEL, highlightbackground=BORDER, highlightthickness=1)
    stats_card.pack(fill=tk.X, pady=(0, 8))

    tk.Label(
        stats_card,
        text="THỐNG KÊ THỜI GIAN THỰC",
        font=("Segoe UI", 9, "bold"),
        bg=BG_PANEL,
        fg=TEXT_MUTED,
    ).pack(anchor="w", padx=12, pady=(8, 4))

    metrics_row = tk.Frame(stats_card, bg=BG_PANEL)
    metrics_row.pack(fill=tk.X, padx=10, pady=(0, 8))

    # Card Lửa
    fire_box = tk.Frame(metrics_row, bg=BG_CARD, highlightbackground="#7f1d1d", highlightthickness=1)
    fire_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
    tk.Label(fire_box, text="LỬA (FIRE)", font=("Segoe UI", 8, "bold"), bg=BG_CARD, fg="#fca5a5").pack(
        anchor="w", padx=10, pady=(6, 0)
    )
    fire_val_label = tk.Label(fire_box, text="0 vùng", font=("Segoe UI", 16, "bold"), bg=BG_CARD, fg=TEXT_MAIN)
    fire_val_label.pack(anchor="w", padx=10)
    fire_sub_label = tk.Label(
        fire_box, text="Conf: 0% • 0 px²", font=("Consolas", 8), bg=BG_CARD, fg=TEXT_MUTED
    )
    fire_sub_label.pack(anchor="w", padx=10, pady=(0, 6))

    # Card Khói
    smoke_box = tk.Frame(metrics_row, bg=BG_CARD, highlightbackground="#78350f", highlightthickness=1)
    smoke_box.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
    tk.Label(smoke_box, text="KHÓI (SMOKE)", font=("Segoe UI", 8, "bold"), bg=BG_CARD, fg="#fcd34d").pack(
        anchor="w", padx=10, pady=(6, 0)
    )
    smoke_val_label = tk.Label(smoke_box, text="0 vùng", font=("Segoe UI", 16, "bold"), bg=BG_CARD, fg=TEXT_MAIN)
    smoke_val_label.pack(anchor="w", padx=10)
    smoke_sub_label = tk.Label(
        smoke_box, text="Conf: 0% • 0 px²", font=("Consolas", 8), bg=BG_CARD, fg=TEXT_MUTED
    )
    smoke_sub_label.pack(anchor="w", padx=10, pady=(0, 6))

    # Thanh xác nhận báo động + bộ đếm cảnh báo
    confirm_row = tk.Frame(stats_card, bg=BG_PANEL)
    confirm_row.pack(fill=tk.X, padx=12, pady=(0, 4))
    confirm_label = tk.Label(
        confirm_row,
        text=f"Xác nhận báo động: 0/{settings['confirm_frames']} frame",
        font=("Segoe UI", 8),
        bg=BG_PANEL,
        fg=TEXT_MUTED,
    )
    confirm_label.pack(side=tk.LEFT)
    alerts_count_label = tk.Label(
        confirm_row,
        text="Đã cảnh báo: 0",
        font=("Segoe UI", 8, "bold"),
        bg=BG_PANEL,
        fg=ACCENT_CYAN,
    )
    alerts_count_label.pack(side=tk.RIGHT)

    confirm_bar = ttk.Progressbar(
        stats_card,
        style="Alert.Horizontal.TProgressbar",
        orient="horizontal",
        mode="determinate",
        maximum=max(1, settings["confirm_frames"]),
        value=0,
    )
    confirm_bar.pack(fill=tk.X, padx=12, pady=(0, 10))

    # --- Notebook 3 Tab ---
    notebook = ttk.Notebook(right_col, style="Dark.TNotebook")
    notebook.pack(fill=tk.BOTH, expand=True)

    tab_thresh = tk.Frame(notebook, bg=BG_PANEL)
    tab_tg = tk.Frame(notebook, bg=BG_PANEL)
    tab_log = tk.Frame(notebook, bg=BG_PANEL)
    notebook.add(tab_thresh, text="  Ngưỡng  ")
    notebook.add(tab_tg, text="  Telegram  ")
    notebook.add(tab_log, text="  Nhật ký  ")

    # ========================
    # TAB 1: Ngưỡng phát hiện
    # ========================
    fire_conf_var = DoubleVar(value=settings["fire_conf"])
    smoke_conf_var = DoubleVar(value=settings["smoke_conf"])
    iou_var = DoubleVar(value=settings["iou"])
    confirm_var = IntVar(value=settings["confirm_frames"])
    min_area_var = IntVar(value=settings["min_box_area"])
    sound_var = BooleanVar(value=settings["enable_sound"])

    def sync_detection_settings(*_args):
        try:
            cf = max(1, min(15, int(confirm_var.get())))
        except Exception:
            cf = 3
        try:
            ma = max(0, min(50000, int(min_area_var.get())))
        except Exception:
            ma = 500
        fc = round(float(fire_conf_var.get()), 2)
        sc = round(float(smoke_conf_var.get()), 2)
        iou_v = round(float(iou_var.get()), 2)

        fire_conf_val_lbl.config(text=f"{fc:.2f}")
        smoke_conf_val_lbl.config(text=f"{sc:.2f}")
        iou_val_lbl.config(text=f"{iou_v:.2f}")
        confirm_bar.configure(maximum=cf)

        with state_lock:
            state["fire_conf"] = fc
            state["smoke_conf"] = sc
            state["iou"] = iou_v
            state["confirm_frames"] = cf
            state["min_box_area"] = ma
            state["enable_sound"] = bool(sound_var.get())

    def add_slider_row(parent, title, var, from_, to_):
        frame = tk.Frame(parent, bg=BG_PANEL)
        frame.pack(fill=tk.X, padx=14, pady=(10, 2))
        top = tk.Frame(frame, bg=BG_PANEL)
        top.pack(fill=tk.X)
        tk.Label(top, text=title, font=("Segoe UI", 9, "bold"), bg=BG_PANEL, fg=TEXT_MAIN).pack(side=tk.LEFT)
        val_lbl = tk.Label(top, text=f"{var.get():.2f}", font=("Consolas", 10, "bold"), bg=BG_PANEL, fg=ACCENT_CYAN)
        val_lbl.pack(side=tk.RIGHT)
        scale = ttk.Scale(
            frame,
            from_=from_,
            to=to_,
            orient=tk.HORIZONTAL,
            variable=var,
            style="Dark.Horizontal.TScale",
            command=sync_detection_settings,
        )
        scale.pack(fill=tk.X, pady=(4, 0))
        return val_lbl

    fire_conf_val_lbl = add_slider_row(tab_thresh, "Ngưỡng tin cậy Lửa (Fire Conf)", fire_conf_var, 0.15, 0.95)
    smoke_conf_val_lbl = add_slider_row(tab_thresh, "Ngưỡng tin cậy Khói (Smoke Conf)", smoke_conf_var, 0.15, 0.95)
    iou_val_lbl = add_slider_row(tab_thresh, "Ngưỡng chồng lấp (IoU NMS)", iou_var, 0.10, 0.90)

    # Spinbox xác nhận liên tiếp & diện tích tối thiểu
    spin_grid = tk.Frame(tab_thresh, bg=BG_PANEL)
    spin_grid.pack(fill=tk.X, padx=14, pady=(14, 6))

    r1 = tk.Frame(spin_grid, bg=BG_PANEL)
    r1.pack(fill=tk.X, pady=4)
    tk.Label(
        r1,
        text="Số frame xác nhận liên tiếp:",
        font=("Segoe UI", 9),
        bg=BG_PANEL,
        fg=TEXT_MAIN,
    ).pack(side=tk.LEFT)
    tk.Spinbox(
        r1,
        from_=1,
        to=15,
        width=7,
        textvariable=confirm_var,
        command=sync_detection_settings,
        font=("Consolas", 10),
        bg=BG_INPUT,
        fg=TEXT_MAIN,
        buttonbackground=BG_CARD,
        relief=tk.FLAT,
    ).pack(side=tk.RIGHT)
    confirm_var.trace_add("write", sync_detection_settings)

    r2 = tk.Frame(spin_grid, bg=BG_PANEL)
    r2.pack(fill=tk.X, pady=4)
    tk.Label(
        r2,
        text="Diện tích vùng tối thiểu (px²):",
        font=("Segoe UI", 9),
        bg=BG_PANEL,
        fg=TEXT_MAIN,
    ).pack(side=tk.LEFT)
    tk.Spinbox(
        r2,
        from_=0,
        to=20000,
        increment=250,
        width=7,
        textvariable=min_area_var,
        command=sync_detection_settings,
        font=("Consolas", 10),
        bg=BG_INPUT,
        fg=TEXT_MAIN,
        buttonbackground=BG_CARD,
        relief=tk.FLAT,
    ).pack(side=tk.RIGHT)
    min_area_var.trace_add("write", sync_detection_settings)

    tk.Checkbutton(
        tab_thresh,
        text="Phát âm thanh cảnh báo (Windows Beep)",
        variable=sound_var,
        command=sync_detection_settings,
        font=("Segoe UI", 9),
        bg=BG_PANEL,
        fg=TEXT_MAIN,
        selectcolor=BG_INPUT,
        activebackground=BG_PANEL,
        activeforeground=TEXT_MAIN,
    ).pack(anchor="w", padx=12, pady=(8, 4))

    tk.Label(
        tab_thresh,
        text="Mẹo: Tăng ngưỡng Conf hoặc số frame xác nhận nếu bị báo giả\n(vd: ánh đèn vàng, màn hình). Giảm nếu muốn nhạy hơn.",
        font=("Segoe UI", 8),
        bg=BG_PANEL,
        fg=TEXT_MUTED,
        justify=tk.LEFT,
    ).pack(anchor="w", padx=14, pady=(2, 10))

    # ========================
    # TAB 2: Telegram
    # ========================
    tg_enable_var = BooleanVar(value=settings["enable_telegram"])
    tg_photo_var = BooleanVar(value=settings["telegram_send_photo"])
    tg_token_var = StringVar(value=settings["bot_token"])
    tg_chat_var = StringVar(value=settings["chat_id"])
    tg_cooldown_var = IntVar(value=settings["alert_cooldown"])
    tg_show_token_var = BooleanVar(value=False)

    def sync_telegram_settings(*_args):
        try:
            cd = max(5, min(600, int(tg_cooldown_var.get())))
        except Exception:
            cd = 20
        with state_lock:
            state["enable_telegram"] = bool(tg_enable_var.get())
            state["telegram_send_photo"] = bool(tg_photo_var.get())
            state["bot_token"] = tg_token_var.get().strip()
            state["chat_id"] = tg_chat_var.get().strip()
            state["alert_cooldown"] = cd

    tk.Checkbutton(
        tab_tg,
        text="Bật tự động gửi cảnh báo Telegram",
        variable=tg_enable_var,
        command=sync_telegram_settings,
        font=("Segoe UI", 9, "bold"),
        bg=BG_PANEL,
        fg=TEXT_MAIN,
        selectcolor=BG_INPUT,
        activebackground=BG_PANEL,
        activeforeground=TEXT_MAIN,
    ).pack(anchor="w", padx=12, pady=(10, 2))

    tk.Checkbutton(
        tab_tg,
        text="Gửi kèm ảnh chụp khung hình cảnh báo",
        variable=tg_photo_var,
        command=sync_telegram_settings,
        font=("Segoe UI", 9),
        bg=BG_PANEL,
        fg=TEXT_MAIN,
        selectcolor=BG_INPUT,
        activebackground=BG_PANEL,
        activeforeground=TEXT_MAIN,
    ).pack(anchor="w", padx=12, pady=(0, 8))

    tk.Label(tab_tg, text="Telegram Bot Token:", font=("Segoe UI", 9, "bold"), bg=BG_PANEL, fg=TEXT_MUTED).pack(
        anchor="w", padx=14
    )
    token_entry = tk.Entry(
        tab_tg,
        textvariable=tg_token_var,
        show="•",
        font=("Consolas", 9),
        bg=BG_INPUT,
        fg=TEXT_MAIN,
        insertbackground=TEXT_MAIN,
        relief=tk.FLAT,
        highlightthickness=1,
        highlightbackground=BORDER,
    )
    token_entry.pack(fill=tk.X, padx=14, pady=(3, 2), ipady=4)
    tg_token_var.trace_add("write", sync_telegram_settings)

    def toggle_token_mask():
        token_entry.configure(show="" if tg_show_token_var.get() else "•")

    tk.Checkbutton(
        tab_tg,
        text="Hiện Bot Token",
        variable=tg_show_token_var,
        command=toggle_token_mask,
        font=("Segoe UI", 8),
        bg=BG_PANEL,
        fg=TEXT_MUTED,
        selectcolor=BG_INPUT,
        activebackground=BG_PANEL,
        activeforeground=TEXT_MAIN,
    ).pack(anchor="w", padx=12, pady=(0, 6))

    tk.Label(tab_tg, text="Chat ID nhận cảnh báo:", font=("Segoe UI", 9, "bold"), bg=BG_PANEL, fg=TEXT_MUTED).pack(
        anchor="w", padx=14
    )
    chat_entry = tk.Entry(
        tab_tg,
        textvariable=tg_chat_var,
        font=("Consolas", 9),
        bg=BG_INPUT,
        fg=TEXT_MAIN,
        insertbackground=TEXT_MAIN,
        relief=tk.FLAT,
        highlightthickness=1,
        highlightbackground=BORDER,
    )
    chat_entry.pack(fill=tk.X, padx=14, pady=(3, 8), ipady=4)
    tg_chat_var.trace_add("write", sync_telegram_settings)

    cd_row = tk.Frame(tab_tg, bg=BG_PANEL)
    cd_row.pack(fill=tk.X, padx=14, pady=(0, 10))
    tk.Label(cd_row, text="Chống spam giữa 2 cảnh báo (giây):", font=("Segoe UI", 9), bg=BG_PANEL, fg=TEXT_MAIN).pack(
        side=tk.LEFT
    )
    tk.Spinbox(
        cd_row,
        from_=5,
        to=300,
        increment=5,
        width=6,
        textvariable=tg_cooldown_var,
        command=sync_telegram_settings,
        font=("Consolas", 10),
        bg=BG_INPUT,
        fg=TEXT_MAIN,
        buttonbackground=BG_CARD,
        relief=tk.FLAT,
    ).pack(side=tk.RIGHT)
    tg_cooldown_var.trace_add("write", sync_telegram_settings)

    tg_status_label = tk.Label(
        tab_tg,
        text="Trạng thái Telegram: Đang chờ kiểm tra...",
        font=("Segoe UI", 8),
        bg=BG_CARD,
        fg=TEXT_MUTED,
        wraplength=340,
        justify=tk.LEFT,
        anchor="w",
        padx=10,
        pady=8,
    )
    tg_status_label.pack(fill=tk.X, padx=14, pady=(0, 10))

    def on_verify_telegram():
        sync_telegram_settings()
        with state_lock:
            token = state["bot_token"]
            cid = state["chat_id"]
        set_tg_status("Đang kiểm tra kết nối tới Telegram Bot API...", ACCENT_AMBER)

        def _worker():
            ok, msg = telegram_notifier.verify_credentials(token, cid)
            set_tg_status(msg, ACCENT_GREEN if ok else ACCENT_RED)
            push_log(f"Kiểm tra Telegram: {msg}", "INFO" if ok else "ERROR")

        threading.Thread(target=_worker, daemon=True).start()

    def on_send_test_telegram():
        sync_telegram_settings()
        with state_lock:
            token = state["bot_token"]
            cid = state["chat_id"]
            send_photo = state["telegram_send_photo"]
            frame = None if state["latest_frame"] is None else state["latest_frame"].copy()
            src_name = format_source_display(state["active_source"])

        set_tg_status("Đang gửi tin nhắn thử tới Telegram...", ACCENT_AMBER)

        def _worker():
            temp_path = None
            if send_photo and frame is not None:
                temp_path = os.path.join(ALERTS_DIR, f"test_telegram_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                cv2.imwrite(temp_path, frame)

            caption = (
                "<b>KIỂM TRA KẾT NỐI TELEGRAM — YOLO FIRE DETECTION</b>\n"
                f"Nguồn hiện tại: <code>{html.escape(src_name)}</code>\n"
                f"Thiết bị: <code>{html.escape(short_device)}</code>\n"
                f"Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            )
            ok, msg = telegram_notifier.send_alert(
                token,
                cid,
                caption_html=caption,
                image_path=temp_path,
                send_photo=send_photo,
            )
            set_tg_status(f"Test Telegram: {msg}", ACCENT_GREEN if ok else ACCENT_RED)
            push_log(f"Gửi thử Telegram: {msg}", "INFO" if ok else "ERROR")

        threading.Thread(target=_worker, daemon=True).start()

    tg_btn_row = tk.Frame(tab_tg, bg=BG_PANEL)
    tg_btn_row.pack(fill=tk.X, padx=14, pady=(0, 8))
    make_btn(tg_btn_row, "Kiểm tra Bot", on_verify_telegram, bg=BG_CARD).pack(
        side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
    )
    make_btn(tg_btn_row, "Gửi tin nhắn thử", on_send_test_telegram, bg=ACCENT_BLUE).pack(
        side=tk.RIGHT, fill=tk.X, expand=True
    )

    # Nút lưu & đặt lại cấu hình (dùng chung cho cả Ngưỡng & Telegram)
    def persist_current_settings():
        sync_detection_settings()
        sync_telegram_settings()
        with state_lock:
            payload = {
                "source": state["active_source"],
                "fire_conf": state["fire_conf"],
                "smoke_conf": state["smoke_conf"],
                "iou": state["iou"],
                "confirm_frames": state["confirm_frames"],
                "min_box_area": state["min_box_area"],
                "enable_sound": state["enable_sound"],
                "enable_telegram": state["enable_telegram"],
                "telegram_send_photo": state["telegram_send_photo"],
                "alert_cooldown": state["alert_cooldown"],
                "bot_token": state["bot_token"],
                "chat_id": state["chat_id"],
            }
        try:
            save_settings(payload)
            push_log("Đã lưu cấu hình vào user_settings.json.")
            set_tg_status("Đã lưu toàn bộ cấu hình (ngưỡng & Telegram).", ACCENT_GREEN)
        except Exception as e:
            push_log(f"Lỗi khi lưu cấu hình: {e}", "ERROR")

    def reset_default_detection():
        d = default_settings()
        fire_conf_var.set(d["fire_conf"])
        smoke_conf_var.set(d["smoke_conf"])
        iou_var.set(d["iou"])
        confirm_var.set(d["confirm_frames"])
        min_area_var.set(d["min_box_area"])
        sound_var.set(d["enable_sound"])
        sync_detection_settings()
        push_log("Đã khôi phục ngưỡng phát hiện mặc định từ config.py.")

    thresh_btns = tk.Frame(tab_thresh, bg=BG_PANEL)
    thresh_btns.pack(fill=tk.X, padx=14, pady=(4, 10))
    make_btn(thresh_btns, "Lưu cấu hình", persist_current_settings, bg=ACCENT_BLUE).pack(
        side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6)
    )
    make_btn(thresh_btns, "Mặc định", reset_default_detection, bg=BG_CARD).pack(
        side=tk.RIGHT, fill=tk.X, expand=True
    )

    make_btn(tab_tg, "Lưu cài đặt Telegram & Ngưỡng", persist_current_settings, bg="#0f766e").pack(
        fill=tk.X, padx=14, pady=(2, 10)
    )

    # ========================
    # TAB 3: Nhật ký sự kiện
    # ========================
    log_text = tk.Text(
        tab_log,
        font=("Consolas", 8),
        bg=BG_INPUT,
        fg=TEXT_MAIN,
        relief=tk.FLAT,
        wrap=tk.WORD,
        state=tk.DISABLED,
        padx=8,
        pady=8,
    )
    log_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 6))
    log_text.tag_configure("INFO", foreground=TEXT_MAIN)
    log_text.tag_configure("WARN", foreground=ACCENT_AMBER)
    log_text.tag_configure("ERROR", foreground=ACCENT_RED)
    log_text.tag_configure("ALERT", foreground="#f87171")

    log_btns = tk.Frame(tab_log, bg=BG_PANEL)
    log_btns.pack(fill=tk.X, padx=10, pady=(0, 10))

    def clear_log():
        log_text.configure(state=tk.NORMAL)
        log_text.delete("1.0", tk.END)
        log_text.configure(state=tk.DISABLED)

    def open_server_log():
        if os.path.isfile(LOG_PATH) and sys.platform == "win32":
            os.startfile(LOG_PATH)

    make_btn(log_btns, "Xóa nhật ký", clear_log).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
    make_btn(log_btns, "Mở server.log", open_server_log).pack(side=tk.RIGHT, fill=tk.X, expand=True)

    root.protocol("WM_DELETE_WINDOW", on_close)

    # ========================
    # Hàm gửi cảnh báo Telegram khi phát hiện cháy/khói
    # ========================
    def dispatch_fire_alert(
        image_path: str,
        fire_c: int,
        fire_a: int,
        fire_conf_max: float,
        smoke_c: int,
        smoke_a: int,
        smoke_conf_max: float,
        src_display: str,
    ):
        with state_lock:
            enabled = state["enable_telegram"]
            token = state["bot_token"]
            cid = state["chat_id"]
            send_photo = state["telegram_send_photo"]

        if not enabled:
            return

        set_tg_status("Đang gửi cảnh báo cháy qua Telegram...", ACCENT_AMBER)

        def _send():
            caption = (
                "<b>CẢNH BÁO PHÁT HIỆN CHÁY / KHÓI!</b>\n"
                f"• Lửa: <b>{fire_c}</b> vùng (Max: {fire_conf_max * 100:.0f}%, Diện tích: {fire_a:,} px²)\n"
                f"• Khói: <b>{smoke_c}</b> vùng (Max: {smoke_conf_max * 100:.0f}%, Diện tích: {smoke_a:,} px²)\n"
                f"• Nguồn: <code>{html.escape(src_display)}</code>\n"
                f"• Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            )
            ok, msg = telegram_notifier.send_alert(
                token,
                cid,
                caption_html=caption,
                image_path=image_path,
                send_photo=send_photo,
            )
            if ok:
                ts = datetime.now().strftime("%H:%M:%S")
                set_tg_status(f"Đã gửi cảnh báo lúc {ts}", ACCENT_GREEN)
                push_log(f"Telegram: {msg}")
            else:
                set_tg_status(f"Gửi Telegram thất bại: {msg}", ACCENT_RED)
                push_log(f"Gửi Telegram thất bại: {msg}", "ERROR")

        threading.Thread(target=_send, daemon=True).start()

    # ========================
    # Luồng nhận diện YOLOv8
    # ========================
    def detect_fire():
        cap = None
        static_frame = None
        is_static = False
        static_alerted = False
        cur_source = None
        streak = 0
        was_confirmed = False
        prev_time = time.time()

        try:
            while True:
                with state_lock:
                    if not state["running"]:
                        break
                    active = state["system_active"]
                    need_switch = state["source_changed"]
                    pending_src = state["pending_source"]
                    fire_conf = state["fire_conf"]
                    smoke_conf = state["smoke_conf"]
                    iou_val = state["iou"]
                    confirm_frames = state["confirm_frames"]
                    min_area = state["min_box_area"]
                    sound_on = state["enable_sound"]
                    cooldown = state["alert_cooldown"]

                # Xử lý chuyển nguồn an toàn ngay trong worker thread
                if need_switch:
                    if cap is not None:
                        cap.release()
                        cap = None
                    static_frame = None
                    static_alerted = False
                    streak = 0
                    was_confirmed = False
                    cur_source = pending_src
                    is_static = is_image_source(cur_source)

                    if is_static:
                        static_frame = cv2.imread(cur_source)
                        ok = static_frame is not None
                        err = "" if ok else f"Không đọc được file ảnh: {cur_source}"
                    else:
                        cap = open_capture(cur_source)
                        ok = bool(cap and cap.isOpened())
                        err = "" if ok else f"Không mở được nguồn: {cur_source}"

                    with state_lock:
                        state["active_source"] = cur_source
                        state["source_changed"] = False
                        state["camera_ok"] = ok
                        state["camera_error"] = err
                        state["streak"] = 0
                        state["status"] = "An toàn"
                        if not ok:
                            state["latest_frame"] = None

                    if ok:
                        push_log(f"Đã mở nguồn thành công: {format_source_display(cur_source)}")
                    else:
                        push_log(err, "ERROR")

                if not active:
                    time.sleep(0.08)
                    continue

                if is_static:
                    if static_frame is None:
                        time.sleep(0.3)
                        continue
                    raw_frame = static_frame.copy()
                else:
                    if cap is None or not cap.isOpened():
                        time.sleep(0.3)
                        continue
                    success, raw_frame = cap.read()
                    if not success or raw_frame is None:
                        if isinstance(cur_source, str) and os.path.isfile(cur_source):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        time.sleep(0.08)
                        continue

                frame = fit_frame_letterbox(raw_frame, VIDEO_W, VIDEO_H)
                base_conf = min(fire_conf, smoke_conf)

                results = model.predict(
                    frame,
                    conf=base_conf,
                    iou=iou_val,
                    device=device,
                    verbose=False,
                )

                fire_c = 0
                smoke_c = 0
                fire_a = 0
                smoke_a = 0
                fire_max_c = 0.0
                smoke_max_c = 0.0

                for r in results:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        conf_val = float(box.conf[0])
                        label_name = str(model.names.get(cls_id, cls_id)).lower()
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        area = max(0, x2 - x1) * max(0, y2 - y1)

                        if area < min_area:
                            continue

                        if "fire" in label_name:
                            if conf_val < fire_conf:
                                continue
                            fire_c += 1
                            fire_a += area
                            fire_max_c = max(fire_max_c, conf_val)
                            draw_label_box(frame, x1, y1, x2, y2, f"FIRE {conf_val * 100:.0f}%", (48, 48, 239))
                        elif "smoke" in label_name:
                            if conf_val < smoke_conf:
                                continue
                            smoke_c += 1
                            smoke_a += area
                            smoke_max_c = max(smoke_max_c, conf_val)
                            draw_label_box(frame, x1, y1, x2, y2, f"SMOKE {conf_val * 100:.0f}%", (11, 158, 245))
                        else:
                            draw_label_box(
                                frame, x1, y1, x2, y2, f"{label_name.upper()} {conf_val * 100:.0f}%", (94, 197, 34)
                            )

                has_detection = (fire_c > 0) or (smoke_c > 0)
                if has_detection:
                    streak = min(confirm_frames, streak + 1)
                else:
                    streak = 0

                confirmed = has_detection and (streak >= confirm_frames)
                if confirmed:
                    new_status = "Nguy hiểm"
                    status_ascii = "ALERT"
                elif has_detection:
                    new_status = "Đang xác nhận"
                    status_ascii = "CHECK"
                else:
                    new_status = "An toàn"
                    status_ascii = "SAFE"

                now = time.time()
                fps = 1.0 / max(1e-3, now - prev_time)
                prev_time = now

                draw_hud(frame, fps, streak, confirm_frames, status_ascii)

                should_alert = False
                with state_lock:
                    state["status"] = new_status
                    state["streak"] = streak
                    state["fire_count"] = fire_c
                    state["smoke_count"] = smoke_c
                    state["fire_area"] = fire_a
                    state["smoke_area"] = smoke_a
                    state["fire_max_conf"] = fire_max_c
                    state["smoke_max_conf"] = smoke_max_c
                    state["fps"] = fps
                    state["camera_ok"] = True
                    state["latest_frame"] = frame
                    state["latest_raw_frame"] = raw_frame

                    if confirmed:
                        cooldown_elapsed = (now - state["last_alert_time"]) >= cooldown
                        if is_static:
                            if not static_alerted:
                                should_alert = True
                                static_alerted = True
                                state["last_alert_time"] = now
                                state["alerts_sent"] += 1
                        else:
                            if (not was_confirmed and cooldown_elapsed) or cooldown_elapsed:
                                should_alert = True
                                state["last_alert_time"] = now
                                state["alerts_sent"] += 1

                was_confirmed = confirmed

                if should_alert:
                    if sound_on:
                        play_alert_sound()
                    img_path = os.path.join(ALERTS_DIR, f"alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
                    cv2.imwrite(img_path, frame)
                    ui_queue.put(
                        (
                            "log",
                            f"[{datetime.now().strftime('%H:%M:%S')}] CẢNH BÁO: Lửa={fire_c} ({fire_max_c * 100:.0f}%), Khói={smoke_c} ({smoke_max_c * 100:.0f}%) → đã lưu {os.path.basename(img_path)}",
                            "ALERT",
                        )
                    )
                    logger.warning(
                        f"CẢNH BÁO: fire={fire_c} (max={fire_max_c:.2f}), smoke={smoke_c} (max={smoke_max_c:.2f}), saved={img_path}"
                    )
                    dispatch_fire_alert(
                        img_path,
                        fire_c,
                        fire_a,
                        fire_max_c,
                        smoke_c,
                        smoke_a,
                        smoke_max_c,
                        format_source_display(cur_source),
                    )

                time.sleep(0.08 if is_static else 0.005)
        except Exception as e:
            logger.exception(f"Lỗi trong luồng detect_fire: {e}")
            push_log(f"Lỗi luồng nhận diện: {e}", "ERROR")
        finally:
            if cap is not None:
                cap.release()

    # ========================
    # Vòng lặp cập nhật giao diện (Main Thread)
    # ========================
    def update_ui():
        with state_lock:
            if not state["running"]:
                return
            active = state["system_active"]
            frame = state["latest_frame"]
            cur_status = state["status"]
            streak = state["streak"]
            confirm_frames = state["confirm_frames"]
            fire_c = state["fire_count"]
            smoke_c = state["smoke_count"]
            fire_a = state["fire_area"]
            smoke_a = state["smoke_area"]
            fire_mc = state["fire_max_conf"]
            smoke_mc = state["smoke_max_conf"]
            fps = state["fps"]
            alerts_sent = state["alerts_sent"]
            camera_ok = state["camera_ok"]
            camera_error = state["camera_error"]

        # Xử lý hàng đợi log & trạng thái Telegram
        while True:
            try:
                item = ui_queue.get_nowait()
            except queue.Empty:
                break
            kind = item[0]
            if kind == "log":
                _, line, level = item
                log_text.configure(state=tk.NORMAL)
                log_text.insert(tk.END, line + "\n", level)
                log_text.see(tk.END)
                log_text.configure(state=tk.DISABLED)
            elif kind == "tg_status":
                _, text, color = item
                tg_status_label.configure(text=text, fg=color)

        clock_label.configure(text=datetime.now().strftime("%H:%M:%S"))
        fps_badge.configure(text=f"{fps:.1f} FPS" if active else "PAUSED")

        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(rgb))
            video_label.configure(image=img, text="")
            video_label.img_tk = img
        elif not camera_ok:
            video_label.configure(
                image="",
                text=camera_error or "Không có tín hiệu camera",
                fg=ACCENT_RED if "Không" in camera_error else TEXT_MUTED,
            )

        if not active:
            status_pill.configure(text="❚❚ TẠM DỪNG", bg="#78350f", fg="#fde68a")
            video_border.configure(highlightbackground=ACCENT_AMBER)
        elif cur_status == "Nguy hiểm":
            status_pill.configure(text="▲ NGUY HIỂM - PHÁT HIỆN CHÁY", bg="#7f1d1d", fg="#fecaca")
            video_border.configure(highlightbackground=ACCENT_RED)
        elif cur_status == "Đang xác nhận":
            status_pill.configure(text="● ĐANG XÁC NHẬN...", bg="#78350f", fg="#fde68a")
            video_border.configure(highlightbackground=ACCENT_AMBER)
        else:
            status_pill.configure(text="● AN TOÀN", bg="#14532d", fg="#86efac")
            video_border.configure(highlightbackground=BORDER)

        fire_val_label.configure(
            text=f"{fire_c} vùng",
            fg="#f87171" if fire_c > 0 else TEXT_MAIN,
        )
        fire_sub_label.configure(text=f"Conf: {fire_mc * 100:.0f}% • {fire_a:,} px²")

        smoke_val_label.configure(
            text=f"{smoke_c} vùng",
            fg="#fbbf24" if smoke_c > 0 else TEXT_MAIN,
        )
        smoke_sub_label.configure(text=f"Conf: {smoke_mc * 100:.0f}% • {smoke_a:,} px²")

        confirm_label.configure(text=f"Xác nhận báo động: {streak}/{confirm_frames} frame")
        confirm_bar.configure(maximum=max(1, confirm_frames), value=min(streak, confirm_frames))
        alerts_count_label.configure(text=f"Đã cảnh báo: {alerts_sent}")

        root.after(30, update_ui)

    # Khởi động luồng nhận diện & tự kiểm tra Telegram 1 lần khi mở app
    push_log(f"Khởi động thành công trên {short_device}. Model classes: {model.names}")
    threading.Thread(target=detect_fire, daemon=True).start()
    on_verify_telegram()
    update_ui()
    root.mainloop()


if __name__ == "__main__":
    main()
