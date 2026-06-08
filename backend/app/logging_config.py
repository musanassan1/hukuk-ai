"""Merkezi logging konfigürasyonu.

Tüm backend uygulaması boyunca tek bir tutarlı, yapılandırılmış (structured)
log formatı sağlar. Hem konsola hem dosyaya yazar.

Kullanım:
    from app.logging_config import get_logger
    logger = get_logger(__name__)
    logger.info("Mesaj", extra={"duration": 0.5, "query": "..."})
"""
import logging
import logging.handlers
import json
import os
from datetime import datetime, timezone
from pathlib import Path


# Log dosyası konumu: backend/logs/hukuk_ai.log
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "hukuk_ai.log"


class StructuredFormatter(logging.Formatter):
    """Her log kaydını JSON formatında yazar.
    
    Structured logging sayesinde loglar programatik olarak okunabilir,
    filtrelenebilir ve analiz edilebilir hale gelir.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Extra alanları ekle (duration, query, sources_count vb.)
        # Standart LogRecord alanlarını hariç tut
        standard_attrs = {
            "name", "msg", "args", "created", "relativeCreated", "exc_info",
            "exc_text", "stack_info", "lineno", "funcName", "pathname",
            "filename", "module", "levelname", "levelno", "msecs",
            "thread", "threadName", "process", "processName", "taskName",
            "message",
        }
        for key, value in record.__dict__.items():
            if key not in standard_attrs and not key.startswith("_"):
                log_entry[key] = value

        # Exception bilgisi varsa ekle
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    """Konsol için okunabilir, renkli ve emoji destekli format."""

    LEVEL_ICONS = {
        "DEBUG": "🔍",
        "INFO": "ℹ️ ",
        "WARNING": "⚠️ ",
        "ERROR": "❌",
        "CRITICAL": "🔥",
    }

    def format(self, record: logging.LogRecord) -> str:
        icon = self.LEVEL_ICONS.get(record.levelname, "  ")
        timestamp = datetime.now().strftime("%H:%M:%S")

        # Extra alanlardan önemli bilgileri çıkar
        extras = []
        standard_attrs = {
            "name", "msg", "args", "created", "relativeCreated", "exc_info",
            "exc_text", "stack_info", "lineno", "funcName", "pathname",
            "filename", "module", "levelname", "levelno", "msecs",
            "thread", "threadName", "process", "processName", "taskName",
            "message",
        }
        for key, value in record.__dict__.items():
            if key not in standard_attrs and not key.startswith("_"):
                if isinstance(value, float):
                    extras.append(f"{key}={value:.2f}s")
                else:
                    extras.append(f"{key}={value}")

        extra_str = f" | {', '.join(extras)}" if extras else ""
        base = f"{icon} [{timestamp}] {record.getMessage()}{extra_str}"

        if record.exc_info and record.exc_info[0] is not None:
            base += f"\n{self.formatException(record.exc_info)}"

        return base


def setup_logging():
    """Logging sistemini konfigüre et. Uygulama başlangıcında bir kez çağrılır."""

    root_logger = logging.getLogger()

    # Eğer zaten konfigüre edilmişse tekrar yapma
    if root_logger.handlers:
        return

    root_logger.setLevel(logging.INFO)

    # --- 1. Konsol Handler (Okunabilir Format) ---
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(ConsoleFormatter())
    root_logger.addHandler(console_handler)

    # --- 2. Dosya Handler (JSON Structured, Rotating) ---
    # Dosya 5 MB'a ulaşınca yeni dosyaya geçer, son 3 dosyayı tutar
    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(StructuredFormatter())
    root_logger.addHandler(file_handler)

    # Uvicorn'un kendi loglarını bastır (çift log görmemek için)
    logging.getLogger("uvicorn.access").handlers = []
    logging.getLogger("uvicorn.error").propagate = False


def get_logger(name: str) -> logging.Logger:
    """Modül bazlı logger döndürür.
    
    Args:
        name: Genellikle __name__ olarak geçilir.
              Ör: "app.rag.chain" → logda "logger": "app.rag.chain" olarak görünür.
    """
    return logging.getLogger(name)
