from __future__ import annotations

import ssl


def get_ssl_verify() -> ssl.SSLContext | bool:
    """
    Use OS native certificate store via `truststore` when available (fixes Windows
    enterprise/antivirus/proxy root CA mismatches with certifi without disabling TLS verification).
    """
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return True
