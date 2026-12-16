"""Logging setup.

Library modules use ``logging.getLogger(__name__)``; only entry points (the CLI) configure it.
"""

import logging

_NOISY_LIBRARIES = ("httpx", "httpx2", "httpcore", "huggingface_hub", "filelock", "urllib3")


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for name in _NOISY_LIBRARIES:  # per-request HTTP chatter from model downloads
        logging.getLogger(name).setLevel(logging.WARNING)
