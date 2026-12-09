"""Filtro per i log di accesso: i WebSocket portano il token nell'indirizzo (`?token=...`, i browser non permettono
header), e uvicorn scriverebbe l'indirizzo completo nel journal. Qui il valore viene oscurato."""
import logging
import re

_TOKEN = re.compile(r"(?i)([?&](?:token|access_token)=)[^&\s\"']+")


def redact(text: str) -> str:
    return _TOKEN.sub(r"\1***", text)


class RedactTokens(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(redact(a) if isinstance(a, str) else a for a in record.args)
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        return True


def install() -> None:
    for name in ("uvicorn.access", "uvicorn.error"):
        logger = logging.getLogger(name)
        if not any(isinstance(f, RedactTokens) for f in logger.filters):
            logger.addFilter(RedactTokens())
