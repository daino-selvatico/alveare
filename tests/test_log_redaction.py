import logging

from runtime.py.server.logs import RedactTokens, install, redact


def test_redact_token_in_query():
    assert redact('"WebSocket /ws/stt?token=alv_abc123" [accepted]') == '"WebSocket /ws/stt?token=***" [accepted]'
    assert redact("/ws/state?x=1&token=alv_zz&y=2") == "/ws/state?x=1&token=***&y=2"
    assert redact("/api/v1/slots") == "/api/v1/slots"


def test_filter_rewrites_uvicorn_access_args():
    # uvicorn.access: msg '%s - "%s %s HTTP/%s" %d', args (client, method, path, version, status)
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4:5", "GET", "/ws/live?token=alv_secret", "1.1", 101), None)
    RedactTokens().filter(rec)
    assert "alv_secret" not in rec.getMessage()


def test_install_is_idempotent():
    install(); install()
    assert sum(isinstance(f, RedactTokens) for f in logging.getLogger("uvicorn.access").filters) == 1
