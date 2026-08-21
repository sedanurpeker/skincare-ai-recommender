from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED = False


def setup_logging(log_dir: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """
    Proje genelinde kullanılan tek merkezi logger kurulumu.
    Streamlit yeniden çalıştırmalarında (rerun) tekrar tekrar handler eklenmesini önler.
    """
    global _CONFIGURED
    logger = logging.getLogger("skincare_ai")

    if _CONFIGURED:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    # File handler (best-effort; ortam salt-okunursa sessizce geç)
    if log_dir is not None:
        try:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_dir / "app.log", encoding="utf-8")
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)
        except Exception:
            logger.warning("Log dosyasına yazılamadı, sadece konsola loglanacak.")

    _CONFIGURED = True
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("skincare_ai")
