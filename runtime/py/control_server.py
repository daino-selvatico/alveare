"""Control server di alveare: monta i router e avvia uvicorn.

La logica sta in `runtime/py/server/` (fase 1d-2, docs/ROADMAP_1.0.md):

* `context`        stato condiviso (config, slot legacy, auth, catalogo, job, eventi, operaio)
* `engines`        avvio/arresto degli slot legacy LLM/STT/TTS
* `routes_legacy`  rotte storiche della web UI (stato, controllo, chat, upload, tool, live)
* `routes_models`  installazione modelli, kernel NPU
* `routes_audio`   API audio OpenAI, TTS/STT HTTP e WebSocket
* `tls`            certificato autofirmato

Questo file viene eseguito come script dal launcher `./alveare`: nessun modulo deve importarlo
(si avrebbe una seconda copia dello stato). I nomi riesportati qui sotto servono al launcher e ai test.
"""
import os
import sys
import signal
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from runtime.py.version import __version__ as ALVEARE_VERSION  # noqa: E402
from runtime.py.api_v1 import create_state_router, create_v1_router  # noqa: E402
from runtime.py.auth import AuthMiddleware  # noqa: E402
from runtime.py.auth_api import create_auth_router  # noqa: E402
from runtime.py.devices import default_probe  # noqa: E402
from runtime.py.worker_api import create_worker_router  # noqa: E402
from runtime.py.server import context, routes_audio, routes_legacy, routes_models  # noqa: E402
from runtime.py.server.context import (  # noqa: E402,F401  (riesportati per test e strumenti)
    RUNTIME_INFO, ModelSlot, ServerState, event_hub, get_auth_mode, get_catalog, get_slot_manager,
    get_token_store, get_worker_service, job_registry, load_config, save_config, setup_state, state,
)
from runtime.py.server.engines import (  # noqa: E402,F401
    discover_models, get_stt_engine, shutdown_all, start_inference_server, start_llm_slot, start_stt_slot,
    start_tts_slot, stop_inference_server, stop_slot,
)
from runtime.py.server.routes_models import ModelSetupRequest, kernel_build, start_model_setup  # noqa: E402,F401
from runtime.py.server.tls import DEFAULT_CERT_FILE, DEFAULT_KEY_FILE, ensure_ssl_certs  # noqa: E402,F401

app = FastAPI(title="Alveare Control & Web UI Backend", version=ALVEARE_VERSION)

app.include_router(create_worker_router(lambda: context.get_worker_service()))
app.include_router(create_v1_router(default_probe, context.get_catalog, lambda: context.get_slot_manager(),
                                    lambda: context.job_registry))
app.include_router(create_state_router(lambda: context.event_hub))
app.include_router(create_auth_router(context.get_token_store, lambda: RUNTIME_INFO["cert_file"],
                                      lambda: RUNTIME_INFO["port"], lambda: RUNTIME_INFO["scheme"]))
app.include_router(routes_legacy.router)
app.include_router(routes_models.router)
app.include_router(routes_audio.router)

# Ordine: l'ultimo middleware aggiunto è il più esterno. CORS fuori, così le risposte di errore
# dell'autenticazione hanno comunque gli header CORS per la UI di sviluppo.
app.add_middleware(AuthMiddleware, store_getter=lambda: context.get_token_store(),
                   mode_getter=lambda: context.get_auth_mode())

# CORS: la UI è servita dallo stesso server (stessa origine, CORS non serve). Cross-origin solo per lo
# sviluppo locale (Vite su localhost) e per origini aggiunte in config "auth.cors_origins".
# Niente credenziali via cookie: i token viaggiano in header.
app.add_middleware(
    CORSMiddleware,
    allow_origins=context._cors_origins(),
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

import atexit  # noqa: E402
atexit.register(shutdown_all)


@app.on_event("startup")
def on_startup():
    preload_stt = os.getenv("ALVEARE_PRELOAD_STT", "1")
    if preload_stt.lower() in ("1", "true", "yes"):
        stt_slot = state.slots.get("stt")
        stt_model = os.getenv("ALVEARE_STT_MODEL", (stt_slot.model if stt_slot and stt_slot.model else "openai/whisper-large-v3-turbo"))
        stt_device = os.getenv("ALVEARE_STT_DEVICE", (stt_slot.device if stt_slot and stt_slot.device else "cpu"))
        print(f"[ControlServer] Preloading Whisper STT slot ({stt_model}) on {stt_device}...")
        start_stt_slot(model=stt_model, device=stt_device)


@app.on_event("startup")
async def start_event_hub():
    event_hub.start()


@app.on_event("shutdown")
def on_shutdown():
    shutdown_all()


def handle_control_signal(sig, frame):
    print(f"\n[ControlServer] Signal {sig} received, stopping inference server and shutting down...")
    shutdown_all()
    sys.exit(0)


signal.signal(signal.SIGINT, handle_control_signal)
signal.signal(signal.SIGTERM, handle_control_signal)

# Serve built frontend static files if available.
#
# index.html MUST NOT be cached: the bundle filenames are content-hashed, so a rebuilt
# UI is only picked up if the browser re-reads index.html to learn the new hashes.
# Serving it cacheable is why a rebuilt frontend can keep showing the old UI until a
# hard refresh. The hashed assets themselves stay cacheable (they never change content).
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if FRONTEND_DIST.exists():
    # A middleware (not a route) because the StaticFiles mount below also answers "/",
    # and it wins regardless of registration order.
    @app.middleware("http")
    async def _no_cache_html(request, call_next):
        response = await call_next(request)
        if response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="static")

if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Alveare Control Server")
    parser.add_argument("--host", default=os.getenv("ALVEARE_CONTROL_HOST", "0.0.0.0"), help="Host to bind")
    parser.add_argument("--port", type=int, default=int(os.getenv("ALVEARE_CONTROL_PORT", "8080")), help="Port to bind")
    parser.add_argument("--ssl", action="store_true", default=os.getenv("ALVEARE_SSL", "").lower() in ("1", "true", "yes"), help="Enable SSL/HTTPS")
    parser.add_argument("--ssl-cert", default=os.getenv("ALVEARE_SSL_CERT", ""), help="Path to SSL certificate")
    parser.add_argument("--ssl-key", default=os.getenv("ALVEARE_SSL_KEY", ""), help="Path to SSL private key")
    parser.add_argument("--ssl-port", type=int, default=int(os.getenv("ALVEARE_SSL_PORT", "8443")), help="Default port for SSL")
    parser.add_argument("--no-ssl", action="store_true", default=False, help="Explicitly disable SSL")

    args = parser.parse_args()

    use_ssl = False
    cert_file = None
    key_file = None

    if not args.no_ssl:
        if args.ssl or args.ssl_cert or args.ssl_key:
            use_ssl = True
            cert_file, key_file = ensure_ssl_certs(args.ssl_cert or None, args.ssl_key or None)
        elif DEFAULT_CERT_FILE.exists() and DEFAULT_KEY_FILE.exists() and os.getenv("ALVEARE_SSL", "") != "0":
            use_ssl = True
            cert_file = DEFAULT_CERT_FILE
            key_file = DEFAULT_KEY_FILE

    host = args.host
    port = args.port

    # If SSL requested and port was left at default 8080 (without explicit env ALVEARE_CONTROL_PORT), use ssl_port
    if use_ssl and port == 8080 and "ALVEARE_CONTROL_PORT" not in os.environ:
        port = args.ssl_port

    from runtime.py.server import logs as _logs
    _logs.install()
    RUNTIME_INFO.update(scheme="https" if (use_ssl and cert_file) else "http", port=port, cert_file=cert_file)
    print(f"[Alveare Control Server] Autenticazione: modalità {get_auth_mode()}")
    if use_ssl and cert_file and key_file:
        print(f"[Alveare Control Server] Listening on https://{host}:{port} (SSL enabled)")
        print(f"  Cert: {cert_file}")
        print(f"  Key:  {key_file}")
        uvicorn.run(
            app,
            host=host,
            port=port,
            ssl_keyfile=str(key_file),
            ssl_certfile=str(cert_file)
        )
    else:
        print(f"[Alveare Control Server] Listening on http://{host}:{port}")
        uvicorn.run(app, host=host, port=port)
