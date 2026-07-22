"""Rich-backed logging, shared by the CLI and the library."""

from __future__ import annotations

import logging
import os

from rich.console import Console
from rich.logging import RichHandler

_CONSOLE = Console(stderr=True)
_CONFIGURED = False


def setup_logging(level: int | str = logging.INFO) -> None:
    """Install the Rich handler on the ``papagaio`` logger tree (idempotent)."""
    global _CONFIGURED
    if _CONFIGURED:
        logging.getLogger("papagaio").setLevel(level)
        return

    handler = RichHandler(
        console=_CONSOLE,
        rich_tracebacks=True,
        show_path=False,
        markup=True,
        log_time_format="%H:%M:%S",
    )
    root = logging.getLogger("papagaio")
    root.handlers = [handler]
    root.setLevel(level)
    root.propagate = False

    # Third-party chatter we never want in the transcript view.
    for noisy in ("numba", "matplotlib", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger, auto-configuring on first use."""
    if not _CONFIGURED:
        setup_logging(os.environ.get("PAPAGAIO_LOG_LEVEL", "INFO"))
    return logging.getLogger(f"papagaio.{name}" if not name.startswith("papagaio") else name)


def get_console() -> Console:
    """The shared stderr console (stdout stays clean for piped output)."""
    return _CONSOLE
