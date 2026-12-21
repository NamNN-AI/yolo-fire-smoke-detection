import unittest
from unittest.mock import MagicMock, patch

import config
import telegram_notifier


class TestYoloFireConfigAndNotifier(unittest.TestCase):
    def test_thresholds_in_valid_range(self):
        self.assertGreaterEqual(config.FIRE_CONF_THRESHOLD, 0.1)
        self.assertLessEqual(config.FIRE_CONF_THRESHOLD, 1.0)
        self.assertGreaterEqual(config.SMOKE_CONF_THRESHOLD, 0.1)
        self.assertLessEqual(config.SMOKE_CONF_THRESHOLD, 1.0)
        self.assertGreaterEqual(config.CONFIRM_FRAMES, 1)
        self.assertGreaterEqual(config.ALERT_COOLDOWN, 1)

    def test_verify_credentials_rejects_empty(self):
        ok, msg = telegram_notifier.verify_credentials("", "12345")
        self.assertFalse(ok)
        self.assertIn("BOT_TOKEN", msg)

        ok, msg = telegram_notifier.verify_credentials("dummy_token", "")
        self.assertFalse(ok)
        self.assertIn("CHAT_ID", msg)

    @patch("telegram_notifier.requests.post")
    def test_send_text_alert_success(self, mock_post):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"ok": True, "result": {"message_id": 1}}
        mock_post.return_value = resp

        ok, msg = telegram_notifier.send_alert(
            bot_token="test_token",
            chat_id="123456",
            caption_html="<b>Test</b>",
            send_photo=False,
        )
        self.assertTrue(ok)
        self.assertIn("Telegram", msg)


if __name__ == "__main__":
    unittest.main()
