from __future__ import annotations

from veritas.config import configure_tls

__version__ = "0.1.0"

configure_tls()

__all__ = ["__version__", "configure_tls"]
