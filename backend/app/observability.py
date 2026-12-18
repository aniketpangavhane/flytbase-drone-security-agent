"""Optional Langfuse observability helper (strict no-op when env keys are missing)."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv
from langfuse import Langfuse

DEFAULT_ENV_PATH: Path = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_LANGFUSE_HOST: str = "https://cloud.langfuse.com"

logger = logging.getLogger(__name__)

_cached_key: tuple[str, str, str] | None = None
_cached_client: Any | None = None
_override_client: Any | None = None


class NoopSpan:
    """No-op span returned when Langfuse keys are not configured."""

    def update(self, **kwargs: Any) -> None:  # noqa: D401, ARG002
        """Ignore updates when tracing is disabled."""
        return None


def set_langfuse_client_for_tests(client: Any | None) -> None:
    """Inject a mock Langfuse client in unit tests (pass None to clear override)."""
    global _override_client  # noqa: PLW0603
    _override_client = client


def reset_langfuse_client() -> None:
    """Clear cached Langfuse client state."""
    global _cached_key, _cached_client, _override_client  # noqa: PLW0603
    _cached_key = None
    _cached_client = None
    _override_client = None


def is_langfuse_configured(*, env_path: Path | str | None = None) -> bool:
    """Return True only when both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are non-empty."""
    if _override_client is not None:
        return True
    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path))
    elif DEFAULT_ENV_PATH.exists():
        load_dotenv(dotenv_path=DEFAULT_ENV_PATH)

    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    return bool(pub and sec)


def get_langfuse_client(*, env_path: Path | str | None = None) -> Any | None:
    """Return a cached Langfuse client when env keys are set, else None (strict no-op)."""
    global _cached_key, _cached_client  # noqa: PLW0603

    if _override_client is not None:
        return _override_client

    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path))
    elif DEFAULT_ENV_PATH.exists():
        load_dotenv(dotenv_path=DEFAULT_ENV_PATH)

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not public_key or not secret_key:
        return None

    host = (
        os.getenv("LANGFUSE_HOST", "").strip()
        or os.getenv("LANGFUSE_BASE_URL", "").strip()
        or DEFAULT_LANGFUSE_HOST
    )
    key = (public_key, secret_key, host)
    if _cached_client is not None and _cached_key == key:
        return _cached_client

    try:
        _cached_client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
        _cached_key = key
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to initialize Langfuse client (%s); tracing disabled.", exc)
        _cached_client = None
        _cached_key = None
        return None

    return _cached_client


@contextmanager
def trace_span(
    name: str,
    *,
    as_type: str = "span",
    input: Any = None,  # noqa: A002
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
    flush_on_exit: bool = False,
) -> Iterator[Any]:
    """Open a Langfuse observation span if configured, otherwise yield a strict NoopSpan."""
    client = get_langfuse_client()
    if client is None:
        yield NoopSpan()
        return

    obs_kwargs: dict[str, Any] = {
        "name": name,
        "as_type": as_type,
        "input": input,
        "metadata": metadata,
    }
    if model is not None:
        obs_kwargs["model"] = model

    try:
        cm = client.start_as_current_observation(**obs_kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Langfuse span '%s' failed to start (%s); continuing.", name, exc)
        yield NoopSpan()
        return

    with cm as span:
        try:
            yield span
        finally:
            if flush_on_exit and hasattr(client, "flush"):
                try:
                    client.flush()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Langfuse flush skipped (%s).", exc)
