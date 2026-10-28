"""
alerts/sound.py
Windows beep alert using winsound (falls back silently on non-Windows).
"""

from __future__ import annotations

import platform
import threading
from core.config import get_config
from core.logger import get_logger

logger = get_logger(__name__)


class SoundAlert:
    def __init__(self):
        cfg = get_config()
        al = cfg.alerts
        self._enabled: bool = bool(al.get("sound_enabled", True))
        self._frequency: int = int(al.get("beep_frequency", 1000))
        self._duration: int = int(al.get("beep_duration", 500))

    def beep(self) -> None:
        """Emit a beep in a background thread so it doesn't block the pipeline."""
        if not self._enabled:
            return
        threading.Thread(target=self._do_beep, daemon=True).start()

    def _do_beep(self) -> None:
        try:
            if platform.system() == "Windows":
                import winsound  # type: ignore
                winsound.Beep(self._frequency, self._duration)
            else:
                # Non-Windows fallback: print bell character
                print("\a", end="", flush=True)
                logger.debug("Sound alert (non-Windows fallback)")
        except Exception as exc:
            logger.warning("Sound alert failed: %s", exc)
