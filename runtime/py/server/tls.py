"""Certificato TLS autofirmato del server."""
import subprocess
from pathlib import Path
from typing import Any, Optional


from runtime.py.server.context import ROOT_DIR

DEFAULT_CERTS_DIR = ROOT_DIR / "certs"
DEFAULT_CERT_FILE = DEFAULT_CERTS_DIR / "cert.pem"
DEFAULT_KEY_FILE = DEFAULT_CERTS_DIR / "key.pem"

def ensure_ssl_certs(cert_path: Optional[Any] = None, key_path: Optional[Any] = None) -> tuple[Path, Path]:
    cert_file = Path(cert_path).resolve() if cert_path else DEFAULT_CERT_FILE
    key_file = Path(key_path).resolve() if key_path else DEFAULT_KEY_FILE

    if cert_file.exists() and key_file.exists():
        return cert_file, key_file

    cert_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.parent.mkdir(parents=True, exist_ok=True)

    # Collect Subject Alternative Names (SAN) for localhost, loopback, LAN IP and wildcard
    sans = {"DNS:localhost", "IP:127.0.0.1"}
    try:
        import socket
        hostname = socket.gethostname()
        if hostname:
            sans.add(f"DNS:{hostname}")
            sans.add(f"DNS:{hostname}.local")
        ip_cmd = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5)
        if ip_cmd.returncode == 0:
            for ip in ip_cmd.stdout.strip().split():
                if ":" not in ip and ip not in ("127.0.0.1", "0.0.0.0"):
                    sans.add(f"IP:{ip}")
    except Exception as e:
        print(f"[SSL] Warning: Unable to query host IPs for SAN: {e}")

    san_str = ",".join(sorted(sans))
    print(f"[SSL] Generating self-signed SSL certificate with SAN: {san_str}")
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(key_file),
        "-out", str(cert_file),
        "-days", "3650",  # i client fissano l'impronta: un rinnovo annuale obbligherebbe a ri-abbinarli
        "-nodes",
        "-subj", "/CN=Alveare",
        "-addext", f"subjectAltName={san_str}"
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"openssl failed (code {res.returncode}): {res.stderr}")

    print(f"[SSL] Certificate generated successfully:\n  Cert: {cert_file}\n  Key:  {key_file}")
    return cert_file, key_file
