import random
import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from groq import Groq
from config import GROQ_API_KEY


# -----------------------------------------
# SETTINGS
# -----------------------------------------

MAX_RETRIES = 3
DEFAULT_RETRY_DELAY = 5
REQUEST_TIMEOUT = 45

# Allow a few chats to make progress at once, but never flood the API.
MAX_CONCURRENT_REQUESTS = 2
MAX_BACKOFF_SECONDS = 15

# Groq rate limits are per API key, so a 429 cooldown is shared. The lock
# only protects the cooldown value; it is never held during a request or
# while sleeping, so one slow chat cannot block every other chat.
_request_slots = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
_client_lock = threading.Lock()
_cooldown_lock = threading.Lock()
_client = None
_cooldown_until = 0.0


# -----------------------------------------
# CLIENT
# -----------------------------------------

def get_groq_client():
    """Return one shared Groq client for the whole application."""

    global _client

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing.")

    if _client is None:
        with _client_lock:
            if _client is None:
                _client = Groq(
                    api_key=GROQ_API_KEY,
                    max_retries=0,
                    timeout=REQUEST_TIMEOUT
                )

    return _client


# -----------------------------------------
# RETRY DELAY PARSING
# -----------------------------------------

def _parse_duration(value):
    """Parse values such as 2, 7.6s, 2m59.5s, 500ms, or an HTTP date."""

    if value is None:
        return None

    raw = str(value).strip()
    if not raw:
        return None

    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        pass

    lowered = raw.lower()
    matches = list(
        re.finditer(
            r"(\d+(?:\.\d+)?)\s*(milliseconds?|msecs?|ms|seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)",
            lowered
        )
    )

    if matches:
        total_seconds = 0.0

        for match in matches:
            amount = float(match.group(1))
            unit = match.group(2)

            if unit in {"ms", "msec", "msecs", "millisecond", "milliseconds"}:
                total_seconds += amount / 1000
            elif unit in {"m", "min", "mins", "minute", "minutes"}:
                total_seconds += amount * 60
            elif unit in {"h", "hr", "hrs", "hour", "hours"}:
                total_seconds += amount * 3600
            else:
                total_seconds += amount

        return total_seconds

    # Retry-After can also be an HTTP date.
    try:
        retry_time = parsedate_to_datetime(raw)
        if retry_time.tzinfo is None:
            retry_time = retry_time.replace(tzinfo=timezone.utc)

        return max(
            0.0,
            (retry_time - datetime.now(timezone.utc)).total_seconds()
        )
    except (TypeError, ValueError, OverflowError):
        return None


def _get_header(headers, name):
    """Read one header from httpx headers or a plain dictionary."""

    if not headers:
        return None

    try:
        value = headers.get(name)
    except AttributeError:
        value = None

    if value is not None:
        return value

    try:
        items = headers.items()
    except AttributeError:
        return None

    for key, current_value in items:
        if str(key).lower() == name:
            return current_value

    return None


def _get_retry_delay(error):
    """Read the most relevant retry delay from Groq response or error."""

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or {}

    # retry-after is provided for 429 responses when available.
    retry_after = _parse_duration(
        _get_header(headers, "retry-after")
    )

    if retry_after is not None and retry_after > 0:
        return max(1.0, retry_after)

    # These headers indicate when the current rate-limit window resets.
    for header_name in (
        "x-ratelimit-reset-tokens",
        "x-ratelimit-reset-requests"
    ):
        reset_delay = _parse_duration(
            _get_header(headers, header_name)
        )

        if reset_delay is not None and reset_delay > 0:
            return max(1.0, reset_delay)

    # Fallback to the delay embedded in the Groq error message. The capture
    # stops at a sentence boundary, not at a decimal point, so "7.6s" keeps
    # its fraction instead of becoming "7".
    error_text = str(error)
    match = re.search(
        r"try again in\s+(.+?)(?:\.(?:\s|$)|!|\n|$)",
        error_text,
        flags=re.IGNORECASE
    )

    if match:
        parsed = _parse_duration(match.group(1))
        if parsed is not None and parsed > 0:
            return max(1.0, parsed)

    return float(DEFAULT_RETRY_DELAY)


# -----------------------------------------
# ERROR HELPERS
# -----------------------------------------

def _get_status_code(error):

    status_code = getattr(
        error,
        "status_code",
        None
    )

    if status_code is None:

        response = getattr(
            error,
            "response",
            None
        )

        status_code = getattr(
            response,
            "status_code",
            None
        )

    try:
        return int(status_code)
    except (TypeError, ValueError):
        return None


def _is_retryable(error, status_code):

    if status_code in (408, 409, 429):
        return True

    if status_code is not None and 500 <= status_code < 600:
        return True

    # The official SDK uses these exception names for connection/timeouts.
    return (
        status_code is None
        and error.__class__.__name__ in {
            "APIConnectionError",
            "APITimeoutError",
            "RateLimitError",
            "InternalServerError"
        }
    )


# -----------------------------------------
# SHARED COOLDOWN
# -----------------------------------------

def _remaining_cooldown():

    with _cooldown_lock:
        return _cooldown_until - time.monotonic()


def _set_cooldown(delay):

    global _cooldown_until

    delay = max(0.0, float(delay))

    with _cooldown_lock:
        _cooldown_until = max(
            _cooldown_until,
            time.monotonic() + delay
        )


def _wait_for_global_cooldown():
    """Wait until the shared 429 cooldown has expired."""

    while True:

        remaining = _remaining_cooldown()

        if remaining <= 0:
            return

        print(
            f"[-] Groq is rate-limited. Requests paused for "
            f"{remaining:.1f}s."
        )

        time.sleep(remaining)


def _backoff_delay(attempt):
    """Exponential backoff with jitter for retryable non-429 errors."""

    base_delay = min(
        2 ** attempt,
        MAX_BACKOFF_SECONDS
    )

    return base_delay + random.uniform(0, 1.0)


def _rate_limit_delay(error):
    """Respect Retry-After and add a little jitter in the safe direction."""

    return _get_retry_delay(error) + random.uniform(0, 0.75)


# -----------------------------------------
# CHAT COMPLETION
# -----------------------------------------

def create_chat_completion(**kwargs):
    """
    Send a Groq chat completion through the shared request manager.

    At most MAX_CONCURRENT_REQUESTS requests run at once. A 429 sets a
    shared cooldown that every chat honors, but no lock is held while
    waiting, so other chats are not blocked behind a sleeping request.
    """

    client = get_groq_client()

    attempt = 0

    while attempt < MAX_RETRIES:

        _wait_for_global_cooldown()

        retry_sleep = None

        with _request_slots:

            # A cooldown may have started while this request waited for a
            # free slot. Release the slot and wait instead of occupying it.
            if _remaining_cooldown() > 0:
                continue

            attempt += 1

            try:

                return client.chat.completions.create(
                    **kwargs
                )

            except Exception as error:

                status_code = _get_status_code(error)

                if (
                    not _is_retryable(error, status_code)
                    or attempt >= MAX_RETRIES
                ):
                    if status_code == 429:
                        delay = _rate_limit_delay(error)
                        _set_cooldown(delay)
                        print(
                            f"[-] Groq retry limit reached. New requests "
                            f"will remain paused for {delay:.1f}s."
                        )

                    raise

                if status_code == 429:

                    delay = _rate_limit_delay(error)

                    _set_cooldown(delay)

                    print(
                        f"[-] Groq rate limit reached "
                        f"(attempt {attempt}/{MAX_RETRIES}, status=429). "
                        f"All chats paused for {delay:.1f}s."
                    )

                else:

                    retry_sleep = _backoff_delay(attempt)

                    print(
                        f"[-] Groq request failed "
                        f"(attempt {attempt}/{MAX_RETRIES}, "
                        f"status={status_code}). "
                        f"Retrying in {retry_sleep:.1f}s..."
                    )

        if retry_sleep is not None:
            time.sleep(retry_sleep)

    raise RuntimeError("Groq request retry loop ended unexpectedly.")


# -----------------------------------------
# END OF FILE
# -----------------------------------------