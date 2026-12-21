import os
import time
from typing import Optional, Tuple

import requests


def _parse_telegram_response(response: requests.Response) -> Tuple[bool, str, dict]:
    try:
        data = response.json()
    except Exception:
        return False, f"HTTP {response.status_code}: Phản hồi không hợp lệ", {}

    if response.status_code == 200 and data.get("ok"):
        return True, "OK", data.get("result", {})

    desc = data.get("description") or response.reason or "Lỗi không xác định"
    return False, f"HTTP {response.status_code}: {desc}", data


def verify_credentials(
    bot_token: str,
    chat_id: str,
    timeout: int = 12,
) -> Tuple[bool, str]:
    """Kiểm tra BOT_TOKEN và CHAT_ID qua API getMe & getChat (không gửi tin nhắn)."""
    token = (bot_token or "").strip()
    cid = str(chat_id or "").strip()
    if not token:
        return False, "Chưa nhập BOT_TOKEN."
    if not cid:
        return False, "Chưa nhập CHAT_ID."

    try:
        r_me = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=timeout)
        ok_me, msg_me, res_me = _parse_telegram_response(r_me)
        if not ok_me:
            return False, f"BOT_TOKEN lỗi ({msg_me})"

        bot_username = res_me.get("username") or res_me.get("first_name") or "Bot"

        r_chat = requests.get(
            f"https://api.telegram.org/bot{token}/getChat",
            params={"chat_id": cid},
            timeout=timeout,
        )
        ok_chat, msg_chat, res_chat = _parse_telegram_response(r_chat)
        if not ok_chat:
            return False, f"Bot @{bot_username} hợp lệ nhưng CHAT_ID lỗi ({msg_chat})"

        chat_name = (
            res_chat.get("title")
            or res_chat.get("username")
            or res_chat.get("first_name")
            or cid
        )
        return True, f"Kết nối tốt: @{bot_username} → {chat_name} ({res_chat.get('type', 'chat')})"
    except requests.Timeout:
        return False, "Hết thời gian kết nối tới api.telegram.org."
    except requests.RequestException as e:
        return False, f"Lỗi mạng: {e}"


def send_alert(
    bot_token: str,
    chat_id: str,
    caption_html: str,
    image_path: Optional[str] = None,
    send_photo: bool = True,
    timeout: int = 15,
    retries: int = 2,
) -> Tuple[bool, str]:
    """Gửi cảnh báo (ảnh hoặc văn bản HTML) qua Telegram với cơ chế thử lại."""
    token = (bot_token or "").strip()
    cid = str(chat_id or "").strip()
    if not token or not cid:
        return False, "Thiếu BOT_TOKEN hoặc CHAT_ID."

    use_photo = bool(send_photo and image_path and os.path.isfile(image_path))
    last_error = "Không rõ nguyên nhân"

    for attempt in range(1, max(1, retries) + 1):
        try:
            if use_photo:
                url = f"https://api.telegram.org/bot{token}/sendPhoto"
                with open(image_path, "rb") as img_file:
                    response = requests.post(
                        url,
                        data={
                            "chat_id": cid,
                            "caption": caption_html,
                            "parse_mode": "HTML",
                        },
                        files={"photo": img_file},
                        timeout=timeout,
                    )
            else:
                url = f"https://api.telegram.org/bot{token}/sendMessage"
                response = requests.post(
                    url,
                    data={
                        "chat_id": cid,
                        "text": caption_html,
                        "parse_mode": "HTML",
                    },
                    timeout=timeout,
                )

            ok, msg, _ = _parse_telegram_response(response)
            if ok:
                mode = "ảnh + mô tả" if use_photo else "tin nhắn"
                return True, f"Đã gửi Telegram ({mode})"

            # Lỗi phía client (400/401/403/404) thì không cần retry
            if 400 <= response.status_code < 500 and response.status_code != 429:
                return False, msg
            last_error = msg
        except requests.Timeout:
            last_error = f"Timeout lần {attempt}/{retries} khi gọi api.telegram.org"
        except requests.RequestException as e:
            last_error = f"Lỗi kết nối lần {attempt}/{retries}: {e}"

        if attempt < retries:
            time.sleep(1.2)

    return False, last_error
