from __future__ import annotations

import logging


def setup_logging(level: int | str = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # httpx logs every request to Ollama at INFO
    logging.getLogger("httpx").setLevel(logging.WARNING)
