"""Durable inbound-message journal for the single-process bot.

The journal records a serializable snapshot of each private text message
before it enters the in-memory batching queue. It is deliberately separate
from the reply queue: the reply queue records generated suggestions, while
this file records work that has not yet produced a durable suggestion.

Lifecycle:
    pending -> processing -> completed
                |  \
                |   -> retry_wait -> processing ...
                -> dead_letter (bounded attempts exhausted)
                -> identity_review (ambiguous queue identity)

Completed, dead-letter, and identity-review records are retained for
inspection and later deduplication. No automatic deletion is performed.
"""

import hashlib
import json
import math
import os
import tempfile
import threading
import time
import uuid

from datetime import datetime

import reply_manager


DATA_FILE_NAME = "inbound_messages.json"
INBOUND_LOCK = threading.RLock()

# A live lease prevents another worker from taking the same record. It is
# intentionally generous because profile analysis and AI generation can be
# slow. Expired leases are recoverable without deleting the record.
INBOUND_LEASE_SECONDS = 1800

MAX_INBOUND_ATTEMPTS = 3
RETRY_BASE_SECONDS = 5
RETRY_MAX_SECONDS = 60

# Each process gets a new run ID. At startup, processing leases from an older
# run are returned to retry_wait because the old process cannot finish them.
RUN_ID = uuid.uuid4().hex

VALID_STATES = {
    "pending",
    "processing",
    "retry_wait",
    "completed",
    "dead_letter",
    "identity_review"
}


class InboundStorageError(Exception):
    """Base error for durable inbound-journal storage problems."""

    def __init__(self, message, path=None, backup_path=None):
        super().__init__(message)
        self.path = path
        self.backup_path = backup_path


class InboundCorruptError(InboundStorageError):
    """The journal bytes are not readable JSON/UTF-8 or are not a list."""


class InboundSchemaError(InboundStorageError):
    """The journal contains a record that cannot be safely processed."""


class InboundLeaseError(InboundStorageError):
    """A processing transition lacked a matching live lease token."""


class InboundIOError(InboundStorageError):
    """The journal could not be read or written."""


class InboundPreservationError(InboundStorageError):
    """The original journal could not be copied before recovery."""


_FAILURE_CACHE = {}


def get_inbound_file():
    """Resolve the journal under the same data directory as the reply queue.

    Looking up reply_manager.DATA_DIR at call time keeps the existing test
    and runtime patching model working without introducing a second path
    configuration.
    """

    return os.path.join(
        reply_manager.DATA_DIR,
        DATA_FILE_NAME
    )


def make_record_id(chat_id, message_id):
    """Stable identity for one Telegram message in one chat."""

    return f"{chat_id}:{message_id}"


def _iso_now():
    return datetime.now().isoformat()


def _parse_iso(value):

    try:
        datetime.fromisoformat(value)
        return True
    except (TypeError, ValueError):
        return False


def _is_scalar_id(value):

    if value is None:
        return True

    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _is_number(value):

    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(float(value))


def _is_valid_record(record):
    """Validate the durable schema before any state transition."""

    if not isinstance(record, dict):
        return False

    if record.get("schema_version") != 1:
        return False

    record_id = record.get("record_id")

    if not isinstance(record_id, str) or not record_id:
        return False

    if not _is_scalar_id(record.get("chat_id")):
        return False

    if record.get("chat_id") is None:
        return False

    if not _is_scalar_id(record.get("message_id")):
        return False

    if record.get("message_id") is None:
        return False

    if record_id != make_record_id(
        record.get("chat_id"),
        record.get("message_id")
    ):
        return False

    if not isinstance(record.get("text"), str):
        return False

    state = record.get("state")

    if state not in VALID_STATES:
        return False

    # Empty/whitespace text is never valid work. It is allowed only in an
    # explicitly quarantined record with a reason, so recovery can preserve
    # and surface it instead of silently processing or deleting it.
    if not record.get("text").strip():

        if state not in ("dead_letter", "identity_review"):
            return False

        if not isinstance(record.get("last_error"), str):
            return False

        if not record.get("last_error").strip():
            return False

    attempts = record.get("attempts")

    if (
        not isinstance(attempts, int)
        or isinstance(attempts, bool)
        or attempts < 0
    ):
        return False

    sequence = record.get("sequence")

    if (
        not isinstance(sequence, int)
        or isinstance(sequence, bool)
        or sequence < 1
    ):
        return False

    for key in ("created_at", "updated_at"):

        value = record.get(key)

        if not isinstance(value, str) or not _parse_iso(value):
            return False

    for key in ("message_date", "completed_at", "dead_letter_at"):

        value = record.get(key)

        if value is not None:
            if not isinstance(value, str) or not _parse_iso(value):
                return False

    for key in ("lease_token", "lease_run_id", "last_error"):

        value = record.get(key)

        if value is not None and not isinstance(value, str):
            return False

    for key in ("lease_expires_at", "next_attempt_at"):

        value = record.get(key)

        if value is not None and not _is_number(value):
            return False

    sender = record.get("sender")

    if sender is not None and not isinstance(sender, dict):
        return False

    # Per-event side-effect ledger. Older journals do not have this field and
    # remain readable, but a malformed ledger is never reset or ignored.
    effects = record.get("effects")

    if effects is not None:

        if not isinstance(effects, dict):
            return False

        for name, details in effects.items():

            if (
                not isinstance(name, str)
                or not name.strip()
                or len(name) > 100
            ):
                return False

            if not isinstance(details, dict):
                return False

            completed_at = details.get("completed_at")

            if (
                not isinstance(completed_at, str)
                or not _parse_iso(completed_at)
            ):
                return False

    return True


def _bytes_sha256(data):
    return hashlib.sha256(data).hexdigest()


def _preserve_bytes(path, data):
    """Preserve exact bytes using the shared collision-safe helper.

    The helper only removes a file it created for this attempt. A pre-existing
    quarantine file at a colliding path is never deleted.
    """

    return reply_manager._preserve_bytes(
        path,
        data,
        "corrupt",
        InboundPreservationError
    )


def _read_bytes(path):

    try:

        with open(path, "rb") as file:
            return file.read()

    except OSError as error:

        raise InboundIOError(
            f"Could not read inbound journal ({type(error).__name__}).",
            path=path
        )


def _load_records_locked(with_status=False):
    """Load under INBOUND_LOCK; callers must not treat errors as empty."""

    path = get_inbound_file()

    if not os.path.exists(path):

        result = []
        status = {
            "status": "missing",
            "path": path,
            "entries": 0,
            "backup_path": None
        }

        if with_status:
            return result, status

        return result

    data = _read_bytes(path)
    key = (path, len(data), _bytes_sha256(data))

    cached_failure = _FAILURE_CACHE.get(path)

    if cached_failure and cached_failure[0] == key:

        error_class = cached_failure[3]

        raise error_class(
            cached_failure[1],
            path=path,
            backup_path=cached_failure[2]
        )

    try:
        text = data.decode("utf-8")

    except UnicodeDecodeError:

        backup_path = _preserve_bytes(path, data)
        message = (
            "Inbound journal is not valid UTF-8; original preserved."
        )
        _FAILURE_CACHE[path] = (
            key,
            message,
            backup_path,
            InboundCorruptError
        )

        raise InboundCorruptError(
            message,
            path=path,
            backup_path=backup_path
        )

    try:
        parsed = json.loads(text)

    except json.JSONDecodeError:

        backup_path = _preserve_bytes(path, data)
        message = (
            "Inbound journal is not valid JSON; original preserved."
        )
        _FAILURE_CACHE[path] = (
            key,
            message,
            backup_path,
            InboundCorruptError
        )

        raise InboundCorruptError(
            message,
            path=path,
            backup_path=backup_path
        )

    if not isinstance(parsed, list):

        backup_path = _preserve_bytes(path, data)
        message = (
            "Inbound journal top-level value is not a list; "
            "original preserved."
        )
        _FAILURE_CACHE[path] = (
            key,
            message,
            backup_path,
            InboundCorruptError
        )

        raise InboundCorruptError(
            message,
            path=path,
            backup_path=backup_path
        )

    invalid = []
    seen_record_ids = set()

    for index, record in enumerate(parsed):

        if not _is_valid_record(record):
            invalid.append(index)
            continue

        record_id = record.get("record_id")

        if record_id in seen_record_ids:
            # Duplicate durable identities make ownership transitions
            # ambiguous. Preserve the whole file and fail closed.
            invalid.append(index)
            continue

        seen_record_ids.add(record_id)

    if invalid:

        backup_path = _preserve_bytes(path, data)
        message = (
            f"Inbound journal has {len(invalid)} invalid record(s); "
            f"original preserved."
        )
        _FAILURE_CACHE[path] = (
            key,
            message,
            backup_path,
            InboundSchemaError
        )

        raise InboundSchemaError(
            message,
            path=path,
            backup_path=backup_path
        )

    status = {
        "status": "empty" if not parsed else "ok",
        "path": path,
        "entries": len(parsed),
        "backup_path": None
    }

    if with_status:
        return parsed, status

    return parsed


def load_records(with_status=False):
    """Load the journal. Missing and valid-empty are distinct via status."""

    with INBOUND_LOCK:
        return _load_records_locked(with_status=with_status)


def _save_records_locked(records):

    if not isinstance(records, list):
        raise InboundSchemaError(
            "Refusing to write a non-list inbound journal.",
            path=get_inbound_file()
        )

    for record in records:

        if not _is_valid_record(record):
            raise InboundSchemaError(
                "Refusing to write an invalid inbound record.",
                path=get_inbound_file()
            )

    path = get_inbound_file()
    directory = os.path.dirname(path) or "."

    temp_file = None

    try:

        os.makedirs(directory, exist_ok=True)

        fd, temp_file = tempfile.mkstemp(
            prefix=os.path.basename(path) + ".",
            suffix=".tmp",
            dir=directory
        )

        with os.fdopen(fd, "w", encoding="utf-8") as file:

            json.dump(
                records,
                file,
                ensure_ascii=False,
                indent=4
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_file, path)
        temp_file = None
        reply_manager._fsync_directory(directory)

    except OSError as error:

        raise InboundIOError(
            f"Could not write inbound journal "
            f"({type(error).__name__}).",
            path=path
        )

    finally:

        if temp_file and os.path.exists(temp_file):

            try:
                os.remove(temp_file)
            except OSError:
                pass


def save_records(records):
    """Atomically replace the journal after validating the current bytes.

    Direct callers cannot silently replace an unreadable journal. Internal
    lifecycle transitions already loaded the file and use the locked writer.
    """

    with INBOUND_LOCK:

        _load_records_locked(with_status=True)
        _save_records_locked(records)


def _read_raw_records_locked():
    """Read a list of records without applying schema validation."""

    path = get_inbound_file()

    if not os.path.exists(path):
        return [], None

    data = _read_bytes(path)

    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:

        backup_path = _preserve_bytes(path, data)

        raise InboundCorruptError(
            f"Inbound journal is not readable JSON "
            f"({type(error).__name__}); original preserved.",
            path=path,
            backup_path=backup_path
        )

    if not isinstance(parsed, list):

        backup_path = _preserve_bytes(path, data)

        raise InboundCorruptError(
            "Inbound journal top-level value is not a list; "
            "original preserved.",
            path=path,
            backup_path=backup_path
        )

    return parsed, data


def quarantine_empty_records():
    """Move empty/whitespace records to dead_letter with a reason.

    This is intentionally a recovery-only operation: enqueue rejects empty
    text before a record exists. The complete original journal is preserved
    before any repair, and no message text is logged.
    """

    with INBOUND_LOCK:

        path = get_inbound_file()

        if not os.path.exists(path):
            return 0

        parsed, data = _read_raw_records_locked()
        now = _iso_now()
        changed = 0

        for index, record in enumerate(parsed):

            if not isinstance(record, dict):
                continue

            text = record.get("text")

            if not isinstance(text, str) or text.strip():
                continue

            if record.get("state") in ("dead_letter", "identity_review"):
                continue

            candidate = dict(record)
            candidate["state"] = "dead_letter"
            candidate["last_error"] = "empty_text_quarantined"
            candidate["dead_letter_at"] = now
            candidate["updated_at"] = now
            candidate["lease_token"] = None
            candidate["lease_run_id"] = None
            candidate["lease_expires_at"] = None
            candidate["next_attempt_at"] = None

            if not _is_valid_record(candidate):

                backup_path = _preserve_bytes(path, data)
                raise InboundSchemaError(
                    "An empty inbound record could not be quarantined "
                    "safely; original preserved.",
                    path=path,
                    backup_path=backup_path
                )

            parsed[index] = candidate
            changed += 1

        if not changed:
            return 0

        backup_path = _preserve_bytes(path, data)
        _save_records_locked(parsed)

        for record in parsed:

            if (
                isinstance(record, dict)
                and record.get("state") == "dead_letter"
                and record.get("last_error") == "empty_text_quarantined"
            ):
                print(
                    f"[!] Inbound record {record.get('record_id')} "
                    f"quarantined as dead_letter "
                    f"(reason=empty_text_quarantined)."
                )

        print(
            f"[-] Preserved the original inbound journal at "
            f"{backup_path} before quarantine."
        )

        return changed


def _normalize_text(text):

    if not isinstance(text, str):
        return ""

    return text.strip()


def _normalize_sender(sender):

    if not isinstance(sender, dict):
        return {
            "display_name": "Unknown",
            "username": None,
            "sender_id": None
        }

    display_name = sender.get("display_name")
    username = sender.get("username")
    sender_id = sender.get("sender_id")

    if not isinstance(display_name, str) or not display_name:
        display_name = "Unknown"

    if not isinstance(username, str) or not username:
        username = None

    if not _is_scalar_id(sender_id):
        sender_id = None

    return {
        "display_name": display_name[:200],
        "username": username[:200] if username else None,
        "sender_id": sender_id
    }


def enqueue_inbound(
    chat_id,
    message_id,
    text,
    message_date=None,
    sender=None
):
    """Persist one incoming message and return (record, created).

    The message is written before the caller is allowed to put its event in
    pending_messages. Empty/non-text content is rejected explicitly; the
    caller should ignore it rather than creating an unprocessable record.

    Existing chat/message identity returns the existing record and
    created=False. It never creates a second record for the same Telegram
    message, including after completion.
    """

    clean_text = _normalize_text(text)

    if not clean_text:
        raise ValueError("Empty or non-text inbound message.")

    if chat_id is None or message_id is None:
        raise ValueError("chat_id and message_id are required.")

    if not _is_scalar_id(chat_id) or not _is_scalar_id(message_id):
        raise ValueError("Invalid chat_id or message_id.")

    if isinstance(message_date, str):
        date_text = message_date
    elif hasattr(message_date, "isoformat"):
        date_text = message_date.isoformat()
    else:
        date_text = _iso_now()

    if not _parse_iso(date_text):
        date_text = _iso_now()

    record_id = make_record_id(chat_id, message_id)
    sender_data = _normalize_sender(sender)

    with INBOUND_LOCK:

        records = _load_records_locked()

        for existing in records:

            if (
                str(existing.get("chat_id")) == str(chat_id)
                and str(existing.get("message_id")) == str(message_id)
            ):
                return dict(existing), False

        now = _iso_now()

        sequence = max(
            (
                int(record.get("sequence", 0))
                for record in records
            ),
            default=0
        ) + 1

        record = {
            "schema_version": 1,
            "effects": {},
            "record_id": record_id,
            "sequence": sequence,
            "chat_id": chat_id,
            "message_id": message_id,
            "text": clean_text,
            "message_date": date_text,
            "sender": sender_data,
            "state": "pending",
            "attempts": 0,
            "created_at": now,
            "updated_at": now,
            "lease_token": None,
            "lease_run_id": None,
            "lease_expires_at": None,
            "next_attempt_at": None,
            "last_error": None,
            "completed_at": None,
            "dead_letter_at": None
        }

        records.append(record)
        _save_records_locked(records)

        return dict(record), True


def _clear_lease(record):

    record["lease_token"] = None
    record["lease_run_id"] = None
    record["lease_expires_at"] = None


def _log_dead_letter(record, reason):
    """Log only durable identity/attempt metadata, never message text."""

    print(
        f"[!] Inbound record {record.get('record_id')} entered "
        f"dead_letter (attempts={record.get('attempts')}, "
        f"reason={reason})."
    )


def _require_lease_token(lease_token):
    if not isinstance(lease_token, str) or not lease_token:
        raise InboundLeaseError(
            "A non-empty processing lease token is required."
        )


def _normalize_lease_ttl(ttl_seconds):
    """Return a finite positive lease duration.

    A non-finite or invalid test/runtime override falls back to the configured
    duration rather than creating an immortal lease.
    """

    default = 1800.0

    try:
        configured = float(INBOUND_LEASE_SECONDS)
    except (TypeError, ValueError):
        configured = default

    if math.isfinite(configured) and configured > 0:
        default = configured

    value = default if ttl_seconds is None else ttl_seconds

    try:
        value = float(value)
    except (TypeError, ValueError):
        value = default

    if not math.isfinite(value) or value <= 0:
        value = default

    return max(0.05, value)


def lease_refresh_interval():
    """Heartbeat interval that renews well before the configured expiry."""

    return max(0.05, min(30.0, _normalize_lease_ttl(None) / 3.0))


def _lease_targets(records, wanted, lease_token):
    """Return matching processing records after atomic ownership checks.

    Any processing record with a missing/mismatched token rejects the whole
    transition. Completed, dead-letter, and identity-review records are left
    untouched; pending/retry records cannot be changed by a processing lease.
    """

    targets = []

    for record in records:

        if str(record.get("record_id")) not in wanted:
            continue

        state = record.get("state")

        if state == "processing":

            if record.get("lease_token") != lease_token:
                raise InboundLeaseError(
                    f"Lease token mismatch for record "
                    f"{record.get('record_id')}."
                )

            try:
                expires_at = float(record.get("lease_expires_at"))
            except (TypeError, ValueError):
                expires_at = 0

            if not math.isfinite(expires_at) or expires_at <= time.time():

                raise InboundLeaseError(
                    f"Lease expired for record "
                    f"{record.get('record_id')}."
                )

            targets.append(record)
            continue

        if state in ("pending", "retry_wait"):
            raise InboundLeaseError(
                f"Record {record.get('record_id')} is not under a lease."
            )

    return targets


def _recover_expired_locked(records, now, run_id=None):
    """Return expired/foreign-run processing records to retry_wait."""

    changed = 0

    for record in records:

        if record.get("state") != "processing":
            continue

        lease_run_id = record.get("lease_run_id")
        lease_expires_at = record.get("lease_expires_at")

        foreign_run = (
            lease_run_id is not None
            and run_id is not None
            and lease_run_id != run_id
        )

        expired = (
            lease_expires_at is None
            or float(lease_expires_at) <= now
        )

        if not (foreign_run or expired):
            continue

        record["updated_at"] = _iso_now()

        if record.get("attempts", 0) >= MAX_INBOUND_ATTEMPTS:

            record["state"] = "dead_letter"
            record["dead_letter_at"] = _iso_now()
            record["last_error"] = (
                "lease_expired_after_retry_limit"
                if expired
                else "interrupted_after_retry_limit"
            )
            _log_dead_letter(record, record["last_error"])

        else:

            record["state"] = "retry_wait"
            record["next_attempt_at"] = now
            record["last_error"] = (
                "lease_expired" if expired else "interrupted_process"
            )

        _clear_lease(record)
        changed += 1

    return changed


def claim_for_messages(chat_id, message_ids, ttl_seconds=None):
    """Claim durable records for one batch before processing.

    Returns a dict with snapshots of claimed records and the identities that
    were untracked, blocked by a live/completed/dead record, or known.

    A caller that sees known records but cannot claim all of them must not
    process a partial batch: it should release and retry later.
    """

    if not message_ids:
        return {
            "claimed": [],
            "known_ids": [],
            "blocked_ids": [],
            "untracked_ids": [],
            "token": None
        }

    ttl = _normalize_lease_ttl(ttl_seconds)

    with INBOUND_LOCK:

        records = _load_records_locked()
        now = time.time()

        changed = _recover_expired_locked(
            records,
            now,
            run_id=RUN_ID
        )

        by_identity = {
            (
                str(record.get("chat_id")),
                str(record.get("message_id"))
            ): record
            for record in records
        }

        requested = []
        seen = set()

        for current_id in message_ids:

            key = str(current_id)

            if key in seen:
                continue

            seen.add(key)
            requested.append(current_id)

        claimed = []
        known_ids = []
        blocked_ids = []
        untracked_ids = []
        batch_token = uuid.uuid4().hex

        for current_id in requested:

            record = by_identity.get(
                (str(chat_id), str(current_id))
            )

            if record is None:
                untracked_ids.append(current_id)
                continue

            known_ids.append(current_id)
            state = record.get("state")

            if state in (
                "completed",
                "dead_letter",
                "identity_review"
            ):

                blocked_ids.append(current_id)
                continue

            if state == "processing":

                blocked_ids.append(current_id)
                continue

            if state == "retry_wait":

                due = record.get("next_attempt_at")

                if due is not None and float(due) > now:

                    blocked_ids.append(current_id)
                    continue

            record["attempts"] = int(record.get("attempts", 0)) + 1

            if record["attempts"] > MAX_INBOUND_ATTEMPTS:

                record["state"] = "dead_letter"
                record["dead_letter_at"] = _iso_now()
                record["last_error"] = "retry_limit"
                record["updated_at"] = _iso_now()
                _clear_lease(record)
                _log_dead_letter(record, "retry_limit")
                blocked_ids.append(current_id)
                changed += 1
                continue

            record["state"] = "processing"
            record["lease_token"] = batch_token
            record["lease_run_id"] = RUN_ID
            record["lease_expires_at"] = now + ttl
            record["updated_at"] = _iso_now()
            record["last_error"] = None

            claimed.append(dict(record))

        if claimed or changed:
            _save_records_locked(records)

        return {
            "claimed": claimed,
            "known_ids": known_ids,
            "blocked_ids": blocked_ids,
            "untracked_ids": untracked_ids,
            "token": batch_token if claimed else None
        }


def release_records(record_ids, lease_token, reason="not_processed"):
    """Return claimed records to retry_wait without losing or completing."""

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return 0

    _require_lease_token(lease_token)

    with INBOUND_LOCK:

        records = _load_records_locked()
        now = time.time()
        targets = _lease_targets(records, wanted, lease_token)

        for record in targets:

            record["state"] = "retry_wait"
            record["next_attempt_at"] = now
            record["last_error"] = str(reason)[:200]
            record["updated_at"] = _iso_now()
            _clear_lease(record)

        if targets:
            _save_records_locked(records)

        return len(targets)


def mark_completed(record_ids, lease_token):
    """Mark durable work completed only under its matching live lease."""

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return 0

    _require_lease_token(lease_token)

    with INBOUND_LOCK:

        records = _load_records_locked()
        now = _iso_now()
        targets = _lease_targets(records, wanted, lease_token)

        for record in targets:

            record["state"] = "completed"
            record["completed_at"] = now
            record["updated_at"] = now
            record["last_error"] = None
            record["next_attempt_at"] = None
            _clear_lease(record)

        if targets:
            _save_records_locked(records)

        return len(targets)


def mark_failed(record_ids, lease_token, error_type="processing_error"):
    """Move failed leased work to bounded retry_wait or dead_letter."""

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return 0

    _require_lease_token(lease_token)

    with INBOUND_LOCK:

        records = _load_records_locked()
        now_epoch = time.time()
        now_text = _iso_now()
        targets = _lease_targets(records, wanted, lease_token)

        for record in targets:

            attempts = int(record.get("attempts", 0))
            record["last_error"] = str(error_type)[:200]
            record["updated_at"] = now_text
            _clear_lease(record)

            if attempts < MAX_INBOUND_ATTEMPTS:

                delay = min(
                    RETRY_MAX_SECONDS,
                    RETRY_BASE_SECONDS * (2 ** max(0, attempts - 1))
                )

                record["state"] = "retry_wait"
                record["next_attempt_at"] = now_epoch + delay

            else:

                record["state"] = "dead_letter"
                record["dead_letter_at"] = now_text
                record["next_attempt_at"] = None
                _log_dead_letter(record, error_type)

        if targets:
            _save_records_locked(records)

        return len(targets)


def mark_effects_completed(record_ids, lease_token, effect_names):
    """Atomically record successfully committed side effects.

    Ownership is checked for every requested record before any mutation. An
    effect is written only after its persistent side effect has completed;
    callers must never use this to reserve work that has not been applied.
    """

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return 0

    _require_lease_token(lease_token)

    if isinstance(effect_names, str):
        effect_names = [effect_names]

    names = []
    seen = set()

    for name in (effect_names or []):

        if (
            not isinstance(name, str)
            or not name.strip()
            or len(name) > 100
        ):
            raise InboundSchemaError(
                "An effect name must be a non-empty string."
            )

        if name not in seen:
            seen.add(name)
            names.append(name)

    if not names:
        return 0

    with INBOUND_LOCK:

        records = _load_records_locked()
        targets = _lease_targets(records, wanted, lease_token)

        if len(targets) != len(wanted):

            raise InboundLeaseError(
                "Not every record is processing under this lease."
            )

        now = _iso_now()
        changed = False

        for record in targets:

            record_changed = False
            effects = record.get("effects")

            if effects is None:
                effects = {}
                record["effects"] = effects

            for name in names:

                if name in effects:
                    continue

                effects[name] = {"completed_at": now}
                record_changed = True

            if record_changed:
                record["updated_at"] = now
                changed = True

        if changed:
            _save_records_locked(records)

        return len(targets)


def missing_required_effects(record_ids, effect_names):
    """Return required effects not yet committed for each journaled record.

    Legacy records that predate the ledger are skipped rather than rewritten
    or treated as if their historical effects had definitely completed.
    """

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return {}

    if isinstance(effect_names, str):
        effect_names = [effect_names]

    required = [
        name for name in (effect_names or [])
        if isinstance(name, str) and name
    ]

    with INBOUND_LOCK:

        records = _load_records_locked()
        missing = {}

        for record in records:

            record_id = str(record.get("record_id"))

            if record_id not in wanted or "effects" not in record:
                continue

            effects = record.get("effects") or {}
            absent = [name for name in required if name not in effects]

            if absent:
                missing[record_id] = absent

        return missing


def record_effects(record_ids):
    """Return a snapshot of committed effects keyed by record id."""

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return {}

    with INBOUND_LOCK:

        records = _load_records_locked()

        return {
            str(record.get("record_id")): dict(record.get("effects") or {})
            for record in records
            if str(record.get("record_id")) in wanted
        }


def mark_identity_review(
    record_ids,
    lease_token=None,
    reason="queue_identity_ambiguous"
):
    """Quarantine records whose queue identity needs operator review.

    Pending/retry records are quarantined without a lease. If a lease token is
    supplied, only matching processing records are changed. This is not a
    completion and never deletes the record or its message text.
    """

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return 0

    if lease_token is not None:
        _require_lease_token(lease_token)

    with INBOUND_LOCK:

        records = _load_records_locked()
        now = _iso_now()
        targets = []

        for record in records:

            if str(record.get("record_id")) not in wanted:
                continue

            state = record.get("state")

            if state == "processing":

                if lease_token is None:
                    continue

                if record.get("lease_token") != lease_token:
                    raise InboundLeaseError(
                        f"Lease token mismatch for record "
                        f"{record.get('record_id')}."
                    )

                targets.append(record)
                continue

            if state in ("pending", "retry_wait") and lease_token is None:
                targets.append(record)

        for record in targets:

            record["state"] = "identity_review"
            record["last_error"] = str(reason)[:200]
            record["updated_at"] = now
            record["next_attempt_at"] = None
            _clear_lease(record)

        if targets:
            _save_records_locked(records)

        return len(targets)


def refresh_leases(record_ids, lease_token, ttl_seconds=None):
    """Atomically extend every still-owned processing lease.

    Returns False without mutation if any requested record is no longer
    processing under this exact token. Heartbeat callers treat False as a lost
    lease and must not complete or fail the work with the old token.
    """

    if not isinstance(lease_token, str) or not lease_token:
        return False

    wanted = {
        str(current_id)
        for current_id in (record_ids or [])
        if current_id is not None
    }

    if not wanted:
        return False

    ttl = _normalize_lease_ttl(ttl_seconds)

    with INBOUND_LOCK:

        records = _load_records_locked()
        selected = [
            record
            for record in records
            if str(record.get("record_id")) in wanted
        ]

        if not selected or len(selected) != len(wanted):
            return False

        for record in selected:

            if record.get("state") != "processing":
                return False

            if record.get("lease_token") != lease_token:
                return False

        now = time.time()

        for record in selected:
            record["lease_expires_at"] = now + ttl
            record["updated_at"] = _iso_now()

        _save_records_locked(records)
        return True


def dead_letter_summary():
    """Return dead-letter identity/count metadata without message text."""

    with INBOUND_LOCK:

        records = _load_records_locked()
        entries = []

        for record in records:

            if record.get("state") != "dead_letter":
                continue

            entries.append({
                "record_id": record.get("record_id"),
                "attempts": record.get("attempts"),
                "last_error": record.get("last_error"),
                "dead_letter_at": record.get("dead_letter_at")
            })

        return {
            "count": len(entries),
            "records": entries
        }


def recover_startup(run_id=None, now=None):
    """Recover unfinished work from a previous process run.

    - pending records are left pending and become ready.
    - processing records owned by a different run, or whose lease expired,
      return to retry_wait (or dead_letter if attempts are exhausted).
    - retry_wait records are left with their original backoff; ready ones
      are returned by ready_records().
    - completed and dead_letter records are never changed.
    """

    current_run = RUN_ID if run_id is None else run_id
    now_epoch = time.time() if now is None else float(now)

    # Repair only the specific empty-text schema failure first, preserving
    # the complete original before moving those records to dead_letter.
    quarantine_empty_records()

    with INBOUND_LOCK:

        records = _load_records_locked()

        changed = _recover_expired_locked(
            records,
            now_epoch,
            run_id=current_run
        )

        if changed:
            _save_records_locked(records)

        return changed


def recover_expired_leases(now=None):
    """Recover expired leases during normal operation, then save atomically."""

    now_epoch = time.time() if now is None else float(now)

    with INBOUND_LOCK:

        records = _load_records_locked()
        changed = _recover_expired_locked(
            records,
            now_epoch,
            run_id=RUN_ID
        )

        if changed:
            _save_records_locked(records)

        return changed


def ready_records(chat_id=None, now=None):
    """Return pending and due retry_wait records without changing state."""

    now_epoch = time.time() if now is None else float(now)

    with INBOUND_LOCK:

        records = _load_records_locked()
        ready = []

        for record in records:

            if chat_id is not None:
                if str(record.get("chat_id")) != str(chat_id):
                    continue

            state = record.get("state")

            if state == "pending":

                ready.append(dict(record))
                continue

            if state != "retry_wait":
                continue

            due = record.get("next_attempt_at")

            if due is None or float(due) <= now_epoch:
                ready.append(dict(record))

        ready.sort(key=lambda record: record.get("sequence", 0))
        return ready


def get_record(chat_id, message_id):
    """Return a snapshot of one record, or None."""

    with INBOUND_LOCK:

        records = _load_records_locked()

        for record in records:

            if (
                str(record.get("chat_id")) == str(chat_id)
                and str(record.get("message_id")) == str(message_id)
            ):
                return dict(record)

        return None


def state_counts():
    """Return {state: count} for diagnostics and tests."""

    with INBOUND_LOCK:

        counts = {}

        for record in _load_records_locked():

            state = record.get("state")
            counts[state] = counts.get(state, 0) + 1

        return counts
