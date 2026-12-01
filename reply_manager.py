
import os
import json
import math
import time
import uuid
import hashlib
import tempfile
import threading

from datetime import datetime


DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "reply_queue.json")

# جلوگیری از تداخل هنگام ذخیره هم‌زمان صف
QUEUE_LOCK = threading.RLock()


# -----------------------------------------
# STORAGE ERRORS
# -----------------------------------------

class QueueStorageError(Exception):
    """Base error for reply queue storage problems."""

    def __init__(self, message, path=None, backup_path=None):
        super().__init__(message)
        self.path = path
        self.backup_path = backup_path


class QueueCorruptError(QueueStorageError):
    """The queue bytes are not readable JSON/UTF-8 or are not a list."""


class QueueSchemaError(QueueStorageError):
    """The queue is readable but contains no usable records."""


class QueueIOError(QueueStorageError):
    """The queue could not be read or written because of an I/O failure."""


class QueuePreservationError(QueueStorageError):
    """The original queue could not be copied before a recovery decision."""


class QueueIdentityError(QueueStorageError):
    """A queue identity is ambiguous and must not drive automatic work.

    Legacy queue entries may contain a message ID but no chat ID. Such an ID
    cannot be safely assigned to the current chat, and ignoring it could
    create a duplicate. The caller must stop and require operator review.
    """

    def __init__(
        self,
        message,
        path=None,
        backup_path=None,
        message_ids=None,
        legacy_entry_ids=None
    ):
        super().__init__(message, path=path, backup_path=backup_path)
        self.message_ids = list(message_ids or [])
        self.legacy_entry_ids = list(legacy_entry_ids or [])


class ClaimsStorageError(Exception):
    """Base error for processing-claim storage problems."""

    def __init__(self, message, path=None, backup_path=None):
        super().__init__(message)
        self.path = path
        self.backup_path = backup_path


class ClaimsCorruptError(ClaimsStorageError):
    """The claim bytes are not readable JSON/UTF-8."""


class ClaimsSchemaError(ClaimsStorageError):
    """The claim file has no usable claim records."""


class ClaimsIOError(ClaimsStorageError):
    """The claim file could not be read or written."""


class ClaimsPreservationError(ClaimsStorageError):
    """The original claim file could not be copied before recovery."""


_QUEUE_FAILURE_CACHE = {}
_QUEUE_RECOVERY_CACHE = {}
_CLAIM_FAILURE_CACHE = {}
_CLAIM_RECOVERY_CACHE = {}

# -----------------------------------------
# PROCESSING CLAIMS
# -----------------------------------------

# A claim reserves message IDs before learning and AI calls. It is separate
# from the reply queue so existing queue data stays fully compatible.
CLAIM_FILE_NAME = "processing_claims.json"
CLAIM_TTL_SECONDS = 600
CLAIM_LOCK = threading.RLock()

# Claims belong to one bot process run. A new process cannot finish a dead
# process's in-flight batch, so startup recovery discards those leases and
# lets redelivered Telegram events be processed again.
RUN_ID = uuid.uuid4().hex


# -----------------------------------------
# SAFE FILE HELPERS
# -----------------------------------------

def _bytes_sha256(data):
    return hashlib.sha256(data).hexdigest()


def _fsync_directory(directory):
    """Best-effort parent-directory fsync after an atomic replace.

    Windows commonly refuses to open a directory as a file descriptor. That
    is an unsupported platform capability, not a storage failure, so callers
    continue after the file itself has been fsynced.
    """

    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return False

    try:
        os.fsync(fd)
        return True
    except OSError:
        return False
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _preserve_bytes(path, data, label, error_class):
    """Copy exact original bytes to a unique verified file.

    Collision safety is explicit: an exclusive-create failure never causes
    deletion of the existing file. Only a file successfully created by this
    call can be removed during cleanup. The source is never renamed, removed,
    or modified.
    """

    directory = os.path.dirname(path) or "."

    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as error:
        raise error_class(
            f"Could not prepare preservation directory "
            f"({type(error).__name__}).",
            path=path
        )

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    last_error = None

    for attempt in range(20):

        suffix = uuid.uuid4().hex[:12]

        if attempt:
            suffix = f"{suffix}.{attempt}"

        backup_path = f"{path}.{label}.{stamp}.{suffix}"
        created = False

        try:

            with open(backup_path, "xb") as backup:
                created = True
                backup.write(data)
                backup.flush()
                os.fsync(backup.fileno())

            with open(backup_path, "rb") as backup:
                copied = backup.read()

            if (
                len(copied) != len(data)
                or _bytes_sha256(copied) != _bytes_sha256(data)
            ):
                raise OSError("backup size or hash mismatch")

            _fsync_directory(directory)

            return backup_path

        except FileExistsError as error:

            # The candidate already existed. It belongs to an earlier
            # operation; never touch it. Try the next unique candidate.
            last_error = error
            continue

        except Exception as error:

            last_error = error

            if created:
                try:
                    if os.path.exists(backup_path):
                        os.remove(backup_path)
                except OSError:
                    pass

            raise error_class(
                f"Could not preserve {os.path.basename(path)} "
                f"({type(error).__name__}).",
                path=path
            )

    raise error_class(
        f"Could not allocate a unique preservation file for "
        f"{os.path.basename(path)} ({type(last_error).__name__}).",
        path=path
    )


def _read_storage_bytes(path, error_class, label):

    try:

        with open(path, "rb") as file:
            return file.read()

    except OSError as error:

        raise error_class(
            f"Could not read {label} ({type(error).__name__}).",
            path=path
        )


def _is_scalar_id(value):

    if value is None:
        return True

    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _is_valid_queue_entry(item):
    """Lenient validation for current and legacy reply-queue entries.

    Missing legacy fields are allowed. Unknown fields are preserved. Fields
    that are present must have a type the queue operations can use safely.
    """

    if not isinstance(item, dict):
        return False

    for key in ("chat_id", "message_id"):
        if key in item and not _is_scalar_id(item.get(key)):
            return False

    if "id" in item and not _is_scalar_id(item.get("id")):
        return False

    if "status" in item and item.get("status") is not None:
        if not isinstance(item.get("status"), str):
            return False

    for key in (
        "incoming_message",
        "suggested_reply",
        "created_at",
        "updated_at"
    ):
        if key in item and item.get(key) is not None:
            if not isinstance(item.get(key), str):
                return False

    if "requires_human" in item and item.get("requires_human") is not None:
        if not isinstance(item.get("requires_human"), bool):
            return False

    if "message_ids" in item and item.get("message_ids") is not None:

        message_ids = item.get("message_ids")

        if not isinstance(message_ids, list):
            return False

        for current_id in message_ids:
            if not _is_scalar_id(current_id):
                return False

    return True


def _is_usable_chat_id(value):
    """A chat identity must be an actual scalar value, not a placeholder."""

    return (
        value is not None
        and _is_scalar_id(value)
        and str(value) != ""
    )


def _queue_identity_kind(item):
    """Classify one queue entry under the canonical identity model.

    canonical: chat_id and at least one usable message ID are present.
    ambiguous: message ID exists but chat_id is missing; matching by ID alone
               is unsafe.
    unusable: no usable message ID remains; the original entry is retained
              for preservation/manual review but cannot be matched.
    """

    if not isinstance(item, dict):
        return "unusable"

    ids = _collect_item_ids(item)

    if not ids:
        return "unusable"

    if not _is_usable_chat_id(item.get("chat_id")):
        return "ambiguous"

    return "canonical"


def _queue_identity_match(item, chat_id, wanted_ids):
    """Return exact, ambiguous, or none for a candidate queue entry."""

    existing_ids = _collect_item_ids(item)

    if not existing_ids.intersection(wanted_ids):
        return "none"

    existing_chat = item.get("chat_id")

    if not _is_usable_chat_id(existing_chat):
        return "ambiguous"

    if str(existing_chat) == str(chat_id):
        return "exact"

    return "none"


def _queue_entry_display_id(item, index):
    entry_id = item.get("id") if isinstance(item, dict) else None
    if entry_id is None or str(entry_id) == "":
        return f"index:{index}"
    return str(entry_id)


def _queue_failure_key(path, data):
    return (
        path,
        len(data),
        _bytes_sha256(data)
    )


# -----------------------------------------
# LOAD REPLIES
# -----------------------------------------

def load_replies(with_status=False):
    """Load the reply queue without ever turning unreadable data into [].

    Returns [] for a missing file or a valid empty list. Corrupt, non-list,
    or wholly malformed queues raise a specific QueueStorageError. Mixed
    malformed/valid lists keep the valid entries, but first preserve the
    complete original file in a verified quarantine copy.

    with_status=True returns (entries, status) so callers can distinguish
    missing, empty, healthy, and recovered states.
    """

    try:
        os.makedirs(DATA_DIR, exist_ok=True)
    except OSError as error:
        raise QueueIOError(
            f"Could not prepare reply queue directory "
            f"({type(error).__name__}).",
            path=DATA_FILE
        )

    path = DATA_FILE

    with QUEUE_LOCK:

        if not os.path.exists(path):

            result = []
            status = {
                "status": "missing",
                "path": path,
                "entries": 0,
                "invalid_entries": 0,
                "canonical_entries": 0,
                "ambiguous_entries": 0,
                "unusable_entries": 0,
                "identity_review_entries": 0,
                "backup_path": None
            }

            if with_status:
                return result, status

            return result

        data = _read_storage_bytes(
            path,
            QueueIOError,
            "reply queue"
        )

        key = _queue_failure_key(path, data)

        cached_failure = _QUEUE_FAILURE_CACHE.get(path)

        if cached_failure and cached_failure[0] == key:

            error_class = (
                cached_failure[3]
                if len(cached_failure) > 3
                else QueueCorruptError
            )

            raise error_class(
                cached_failure[1],
                path=path,
                backup_path=cached_failure[2]
            )

        try:

            text = data.decode("utf-8")

        except UnicodeDecodeError:

            backup_path = _preserve_bytes(
                path,
                data,
                "corrupt",
                QueuePreservationError
            )

            message = (
                "Reply queue is not valid UTF-8; original preserved."
            )

            _QUEUE_FAILURE_CACHE[path] = (
                key,
                message,
                backup_path,
                QueueCorruptError
            )

            raise QueueCorruptError(
                message,
                path=path,
                backup_path=backup_path
            )

        try:

            parsed = json.loads(text)

        except json.JSONDecodeError:

            backup_path = _preserve_bytes(
                path,
                data,
                "corrupt",
                QueuePreservationError
            )

            message = (
                "Reply queue is not valid JSON; original preserved."
            )

            _QUEUE_FAILURE_CACHE[path] = (
                key,
                message,
                backup_path,
                QueueCorruptError
            )

            raise QueueCorruptError(
                message,
                path=path,
                backup_path=backup_path
            )

        if not isinstance(parsed, list):

            backup_path = _preserve_bytes(
                path,
                data,
                "corrupt",
                QueuePreservationError
            )

            message = (
                "Reply queue top-level value is not a list; "
                "original preserved."
            )

            _QUEUE_FAILURE_CACHE[path] = (
                key,
                message,
                backup_path,
                QueueCorruptError
            )

            raise QueueCorruptError(
                message,
                path=path,
                backup_path=backup_path
            )

        valid_entries = []
        invalid_entries = 0

        for item in parsed:

            if _is_valid_queue_entry(item):
                valid_entries.append(item)
            else:
                invalid_entries += 1

        # Identity-less dictionary entries are retained byte-for-byte in the
        # queue, but they are not "healthy" for deduplication. A queue made
        # entirely of such entries is unsafe to use and fails closed.
        canonical_entries = 0
        ambiguous_entries = 0
        unusable_entries = 0

        for item in valid_entries:

            identity_kind = _queue_identity_kind(item)

            if identity_kind == "canonical":
                canonical_entries += 1
            elif identity_kind == "ambiguous":
                ambiguous_entries += 1
            else:
                unusable_entries += 1

        identity_review_entries = ambiguous_entries + unusable_entries

        # Ambiguous entries still carry a usable message ID, so they are
        # kept and any operation touching that ID fails closed with an
        # explicit identity error. Only a queue with no canonical and no
        # ambiguous entries is entirely unusable.
        if valid_entries and canonical_entries == 0 and ambiguous_entries == 0:

            backup_path = _preserve_bytes(
                path,
                data,
                "unusable",
                QueuePreservationError
            )

            message = (
                "Reply queue has no entry with a usable message identity; "
                "original preserved for operator review."
            )

            _QUEUE_FAILURE_CACHE[path] = (
                key,
                message,
                backup_path,
                QueueSchemaError
            )

            raise QueueSchemaError(
                message,
                path=path,
                backup_path=backup_path
            )

        if invalid_entries and not valid_entries:

            backup_path = _preserve_bytes(
                path,
                data,
                "invalid",
                QueuePreservationError
            )

            message = (
                "Reply queue has no usable dictionary entries; "
                "original preserved."
            )

            _QUEUE_FAILURE_CACHE[path] = (
                key,
                message,
                backup_path,
                QueueSchemaError
            )

            raise QueueSchemaError(
                message,
                path=path,
                backup_path=backup_path
            )

        backup_path = None

        if invalid_entries:

            cached_recovery = _QUEUE_RECOVERY_CACHE.get(path)

            if cached_recovery and cached_recovery[0] == key:

                backup_path = cached_recovery[1]

            else:

                backup_path = _preserve_bytes(
                    path,
                    data,
                    "invalid",
                    QueuePreservationError
                )

                _QUEUE_RECOVERY_CACHE[path] = (
                    key,
                    backup_path,
                    invalid_entries
                )

            print(
                f"[-] Reply queue contained {invalid_entries} invalid "
                f"entr(y/ies); valid entries were kept and the original "
                f"was preserved at {backup_path}."
            )

        if invalid_entries:
            status_name = "recovered"
        elif not valid_entries:
            status_name = "empty"
        elif identity_review_entries:
            status_name = "review_required"
        else:
            status_name = "ok"

        status = {
            "status": status_name,
            "path": path,
            "entries": len(valid_entries),
            "invalid_entries": invalid_entries,
            "canonical_entries": canonical_entries,
            "ambiguous_entries": ambiguous_entries,
            "unusable_entries": unusable_entries,
            "identity_review_entries": identity_review_entries,
            "backup_path": backup_path
        }

        if with_status:
            return valid_entries, status

        return valid_entries


# -----------------------------------------
# SAVE REPLIES
# -----------------------------------------

def _write_replies_path(path, replies):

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
                replies,
                file,
                ensure_ascii=False,
                indent=4
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_file, path)
        temp_file = None
        _fsync_directory(directory)

    except OSError as error:

        raise QueueIOError(
            f"Could not write reply queue ({type(error).__name__}).",
            path=path
        )

    finally:

        if temp_file and os.path.exists(temp_file):

            try:
                os.remove(temp_file)
            except OSError:
                pass


def save_replies(replies, _skip_existing_validation=False):
    """Atomically replace the reply queue.

    By default the existing file is validated first, so a direct replacement
    writer cannot silently turn corrupt bytes into an empty queue. Internal
    callers that just loaded the queue may skip the duplicate read.
    """

    if not isinstance(replies, list):
        raise QueueSchemaError(
            "Refusing to write a non-list reply queue.",
            path=DATA_FILE
        )

    for item in replies:

        if not _is_valid_queue_entry(item):

            raise QueueSchemaError(
                "Refusing to write a malformed reply-queue entry.",
                path=DATA_FILE
            )

    if not _skip_existing_validation:

        # This also preserves corrupt/mixed originals before any overwrite.
        load_replies(with_status=True)

    with QUEUE_LOCK:

        _write_replies_path(DATA_FILE, replies)


# -----------------------------------------
# MESSAGE ID HELPERS
# -----------------------------------------

def _normalize_message_ids(message_ids):

    normalized = []
    seen = set()

    for current_id in message_ids or []:

        if current_id is None or not _is_scalar_id(current_id):
            continue

        text_id = str(current_id)

        if text_id == "" or text_id in seen:
            continue

        seen.add(text_id)
        normalized.append(current_id)

    return normalized


def _collect_item_ids(item):
    """Return every message ID stored on one queue entry."""

    if not isinstance(item, dict):
        return set()

    ids = item.get("message_ids", [])

    if not isinstance(ids, list):
        ids = []

    if item.get("message_id") is not None:
        ids = ids + [item.get("message_id")]

    return {
        str(current_id)
        for current_id in ids
        if (
            current_id is not None
            and _is_scalar_id(current_id)
            and str(current_id) != ""
        )
    }


def is_message_processed(chat_id, message_ids=None):
    """Return True when any requested ID has an exact canonical match.

    This is the legacy any-ID predicate and is retained for backward
    compatibility. It does not prove that every requested ID is present;
    use are_messages_processed() when the whole batch must be present.

    A legacy entry with a matching message ID but no chat ID is ambiguous.
    Raising QueueIdentityError is deliberate: silently ignoring it can
    duplicate a suggestion/send, while treating it as exact could suppress a
    legitimate message in another chat. The caller must request review.
    """

    if not _is_usable_chat_id(chat_id):
        raise QueueSchemaError(
            "A usable chat_id is required for deduplication.",
            path=DATA_FILE
        )

    normalized = _normalize_message_ids(message_ids)

    if not normalized:
        return False

    wanted = {
        str(current_id)
        for current_id in normalized
    }

    ambiguous_entries = []

    with QUEUE_LOCK:

        for index, item in enumerate(load_replies()):

            match = _queue_identity_match(item, chat_id, wanted)

            if match == "exact":
                return True

            if match == "ambiguous":
                ambiguous_entries.append(
                    _queue_entry_display_id(item, index)
                )

    if ambiguous_entries:
        raise QueueIdentityError(
            "Reply queue contains an ambiguous legacy identity for "
            "one or more message IDs; operator review is required.",
            path=DATA_FILE,
            message_ids=normalized,
            legacy_entry_ids=ambiguous_entries
        )

    return False


def are_messages_processed(chat_id, message_ids=None):
    """Return True only when every requested ID has an exact canonical match.

    Empty input is False. If any ambiguous legacy identity intersects the
    request, QueueIdentityError is raised instead of guessing, even if an
    exact canonical entry also matches. This is the explicit all-ID predicate
    for callers that must prove a whole batch is already durable.
    """

    if not _is_usable_chat_id(chat_id):
        raise QueueSchemaError(
            "A usable chat_id is required for deduplication.",
            path=DATA_FILE
        )

    normalized = _normalize_message_ids(message_ids)

    if not normalized:
        return False

    wanted = {
        str(current_id)
        for current_id in normalized
    }

    matched = set()
    ambiguous_entries = []

    with QUEUE_LOCK:

        for index, item in enumerate(load_replies()):

            match = _queue_identity_match(item, chat_id, wanted)

            if match == "exact":
                matched.update(_collect_item_ids(item).intersection(wanted))
            elif match == "ambiguous":
                ambiguous_entries.append(
                    _queue_entry_display_id(item, index)
                )

    if ambiguous_entries:
        raise QueueIdentityError(
            "Reply queue contains an ambiguous legacy identity for "
            "one or more message IDs; operator review is required.",
            path=DATA_FILE,
            message_ids=normalized,
            legacy_entry_ids=ambiguous_entries
        )

    return matched.issuperset(wanted)


# -----------------------------------------
# PROCESSING CLAIM STORAGE
# -----------------------------------------

def _get_claim_file():
    return os.path.join(DATA_DIR, CLAIM_FILE_NAME)


def _is_valid_claim(claim):

    if not isinstance(claim, dict):
        return False

    token = claim.get("token")

    if not isinstance(token, str) or not token:
        return False

    if not _is_usable_chat_id(claim.get("chat_id")):
        return False

    message_ids = claim.get("message_ids")

    if not isinstance(message_ids, list):
        return False

    for current_id in message_ids:
        if (
            current_id is None
            or not _is_scalar_id(current_id)
            or str(current_id) == ""
        ):
            return False

    try:

        expires_at = float(claim.get("expires_at"))

    except (TypeError, ValueError):
        return False

    if isinstance(claim.get("expires_at"), bool):
        return False

    if not math.isfinite(expires_at):
        return False

    if "run_id" in claim and claim.get("run_id") is not None:
        if not isinstance(claim.get("run_id"), str):
            return False

    if "created_at" in claim and claim.get("created_at") is not None:

        created_at = claim.get("created_at")

        if not isinstance(created_at, str):
            return False

        try:
            datetime.fromisoformat(created_at)
        except ValueError:
            return False

    return True


def _claim_failure_key(path, data):
    return (
        path,
        len(data),
        _bytes_sha256(data)
    )


def _load_claims(with_status=False):
    """Load claims without treating unreadable data as an empty file.

    Missing and valid-empty files both return [], but with_status=True
    exposes the difference. Corrupt data raises a ClaimsStorageError and is
    preserved before the error is raised. Mixed valid/malformed lists keep
    the valid claims after preserving the complete original file.
    """

    claim_file = _get_claim_file()

    with CLAIM_LOCK:

        if not os.path.exists(claim_file):

            result = []
            status = {
                "status": "missing",
                "path": claim_file,
                "entries": 0,
                "invalid_entries": 0,
                "backup_path": None
            }

            if with_status:
                return result, status

            return result

        data = _read_storage_bytes(
            claim_file,
            ClaimsIOError,
            "processing claims"
        )

        key = _claim_failure_key(claim_file, data)

        cached_failure = _CLAIM_FAILURE_CACHE.get(claim_file)

        if cached_failure and cached_failure[0] == key:

            error_class = (
                cached_failure[3]
                if len(cached_failure) > 3
                else ClaimsCorruptError
            )

            raise error_class(
                cached_failure[1],
                path=claim_file,
                backup_path=cached_failure[2]
            )

        try:

            text = data.decode("utf-8")

        except UnicodeDecodeError:

            backup_path = _preserve_bytes(
                claim_file,
                data,
                "corrupt",
                ClaimsPreservationError
            )

            message = (
                "Processing claims are not valid UTF-8; "
                "original preserved."
            )

            _CLAIM_FAILURE_CACHE[claim_file] = (
                key,
                message,
                backup_path,
                ClaimsCorruptError
            )

            raise ClaimsCorruptError(
                message,
                path=claim_file,
                backup_path=backup_path
            )

        try:

            parsed = json.loads(text)

        except json.JSONDecodeError:

            backup_path = _preserve_bytes(
                claim_file,
                data,
                "corrupt",
                ClaimsPreservationError
            )

            message = (
                "Processing claims are not valid JSON; "
                "original preserved."
            )

            _CLAIM_FAILURE_CACHE[claim_file] = (
                key,
                message,
                backup_path,
                ClaimsCorruptError
            )

            raise ClaimsCorruptError(
                message,
                path=claim_file,
                backup_path=backup_path
            )

        if isinstance(parsed, list):

            claims = parsed

        elif (
            isinstance(parsed, dict)
            and isinstance(parsed.get("claims"), list)
        ):

            claims = parsed["claims"]

        else:

            backup_path = _preserve_bytes(
                claim_file,
                data,
                "corrupt",
                ClaimsPreservationError
            )

            message = (
                "Processing-claim top-level structure is invalid; "
                "original preserved."
            )

            _CLAIM_FAILURE_CACHE[claim_file] = (
                key,
                message,
                backup_path,
                ClaimsCorruptError
            )

            raise ClaimsCorruptError(
                message,
                path=claim_file,
                backup_path=backup_path
            )

        valid_claims = []
        invalid_claims = 0

        for claim in claims:

            if _is_valid_claim(claim):
                valid_claims.append(claim)
            else:
                invalid_claims += 1

        if invalid_claims and not valid_claims:

            backup_path = _preserve_bytes(
                claim_file,
                data,
                "invalid",
                ClaimsPreservationError
            )

            message = (
                "Processing claims contain no usable records; "
                "original preserved."
            )

            _CLAIM_FAILURE_CACHE[claim_file] = (
                key,
                message,
                backup_path,
                ClaimsSchemaError
            )

            raise ClaimsSchemaError(
                message,
                path=claim_file,
                backup_path=backup_path
            )

        backup_path = None

        if invalid_claims:

            cached_recovery = _CLAIM_RECOVERY_CACHE.get(claim_file)

            if cached_recovery and cached_recovery[0] == key:

                backup_path = cached_recovery[1]

            else:

                backup_path = _preserve_bytes(
                    claim_file,
                    data,
                    "invalid",
                    ClaimsPreservationError
                )

                _CLAIM_RECOVERY_CACHE[claim_file] = (
                    key,
                    backup_path,
                    invalid_claims
                )

            print(
                f"[-] Processing claims contained {invalid_claims} "
                f"invalid record(s); valid records were kept and the "
                f"original was preserved at {backup_path}."
            )

        status = {
            "status": "recovered" if invalid_claims else (
                "empty" if not valid_claims else "ok"
            ),
            "path": claim_file,
            "entries": len(valid_claims),
            "invalid_entries": invalid_claims,
            "backup_path": backup_path
        }

        if with_status:
            return valid_claims, status

        return valid_claims


def _save_claims(claims, validate_existing=True):

    if not isinstance(claims, list):
        raise ClaimsSchemaError(
            "Refusing to write a non-list processing-claim file.",
            path=_get_claim_file()
        )

    for claim in claims:

        if not _is_valid_claim(claim):

            raise ClaimsSchemaError(
                "Refusing to write a malformed processing claim.",
                path=_get_claim_file()
            )

    claim_file = _get_claim_file()

    with CLAIM_LOCK:

        if validate_existing:

            # Direct writers must not overwrite corrupt claim bytes. Internal
            # claim transitions already loaded this file and skip the read.
            _load_claims(with_status=True)

        temp_file = None

        try:

            os.makedirs(DATA_DIR, exist_ok=True)

            fd, temp_file = tempfile.mkstemp(
                prefix=os.path.basename(claim_file) + ".",
                suffix=".tmp",
                dir=os.path.dirname(claim_file) or "."
            )

            with os.fdopen(fd, "w", encoding="utf-8") as file:

                json.dump(
                    claims,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

                file.flush()
                os.fsync(file.fileno())

            os.replace(temp_file, claim_file)
            temp_file = None
            _fsync_directory(os.path.dirname(claim_file) or ".")

        except OSError as error:

            raise ClaimsIOError(
                f"Could not write processing claims "
                f"({type(error).__name__}).",
                path=claim_file
            )

        finally:

            if temp_file and os.path.exists(temp_file):

                try:
                    os.remove(temp_file)
                except OSError:
                    pass


def _prune_claims(claims):
    """Drop malformed claims and claims whose processing lease expired."""

    now = time.time()
    active = []

    for claim in claims:

        if not isinstance(claim, dict):
            continue

        try:
            expires_at = float(claim.get("expires_at", 0))
        except (TypeError, ValueError):
            expires_at = 0

        if math.isfinite(expires_at) and expires_at > now:
            active.append(claim)

    return active


def recover_orphaned_claims():
    """Discard processing leases left by a previous bot process.

    The reply queue is the durable source of truth. A new process cannot
    finish an old process's in-flight batch, so keeping the old lease would
    only block redelivered Telegram events until it expires. Completed work
    is still protected by the queue and is never removed here.

    This assumes the supported single-bot-process deployment. Two bot
    processes sharing one data directory are not supported.
    """

    with CLAIM_LOCK:

        claims, status = _load_claims(with_status=True)

        claims = _prune_claims(claims)

        active = [
            claim
            for claim in claims
            if claim.get("run_id") == RUN_ID
        ]

        removed = len(claims) - len(active)

        if removed or status.get("status") == "recovered":

            _save_claims(active, validate_existing=False)

        return removed


def _normalize_claim_ttl(ttl_seconds):
    """Return a finite positive claim duration.

    Invalid or non-finite overrides fall back to the configured duration so a
    malformed TTL cannot create an immortal or immediately expired claim.
    """

    default = 600.0

    try:
        configured = float(CLAIM_TTL_SECONDS)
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

    return max(1.0, value)


def _claim_batch(
    chat_id,
    message_ids,
    ttl_seconds=None,
    allow_partial=False
):
    """Reserve message IDs and return the claim plus the IDs reserved.

    With allow_partial=False, any already-queued or claimed ID rejects the
    whole batch, preserving the original claim_messages behavior. With
    allow_partial=True, only IDs that are still free are reserved, so an
    overlapping redelivery cannot hide a new message in the same batch.
    """

    if not _is_usable_chat_id(chat_id):
        raise QueueSchemaError(
            "A usable chat_id is required to claim messages.",
            path=DATA_FILE
        )

    normalized = _normalize_message_ids(message_ids)

    if not normalized:
        return None

    token = uuid.uuid4().hex

    ttl = _normalize_claim_ttl(ttl_seconds)

    with CLAIM_LOCK:

        claims = _prune_claims(_load_claims())

        blocked_ids = set()
        ambiguous_entries = []

        # Existing queue entries are authoritative, and active claims for
        # this chat must block too. Holding QUEUE_LOCK until the new claim is
        # written closes the gap where a suggestion could be saved between
        # the queue check and the claim write. A legacy entry without a chat
        # ID is not silently skipped: it stops the claim for manual review.
        with QUEUE_LOCK:

            for index, item in enumerate(load_replies()):

                match = _queue_identity_match(
                    item,
                    chat_id,
                    set(str(current_id) for current_id in normalized)
                )

                if match == "exact":
                    blocked_ids.update(_collect_item_ids(item))
                elif match == "ambiguous":
                    ambiguous_entries.append(
                        _queue_entry_display_id(item, index)
                    )

            if ambiguous_entries:
                raise QueueIdentityError(
                    "Reply queue contains an ambiguous legacy identity for "
                    "this batch; operator review is required.",
                    path=DATA_FILE,
                    message_ids=normalized,
                    legacy_entry_ids=ambiguous_entries
                )

            for claim in claims:

                if str(claim.get("chat_id")) != str(chat_id):
                    continue

                claim_ids = claim.get("message_ids", [])

                if not isinstance(claim_ids, list):
                    continue

                blocked_ids.update(
                    str(current_id)
                    for current_id in claim_ids
                    if current_id is not None
                )

            reserved_ids = [
                current_id
                for current_id in normalized
                if str(current_id) not in blocked_ids
            ]

            if normalized:

                # Nothing new: do not create an empty claim.
                if not reserved_ids:

                    _save_claims(claims, validate_existing=False)
                    return None

                # Original all-or-nothing behavior for claim_messages.
                if (
                    not allow_partial
                    and len(reserved_ids) != len(normalized)
                ):

                    _save_claims(claims, validate_existing=False)
                    return None

            claims.append({
                "token": token,
                "run_id": RUN_ID,
                "chat_id": chat_id,
                "message_ids": reserved_ids,
                "created_at": datetime.now().isoformat(),
                "expires_at": time.time() + ttl
            })

            _save_claims(claims, validate_existing=False)

    return {
        "token": token,
        "message_ids": reserved_ids
    }


def claim_messages(
    chat_id,
    message_ids,
    ttl_seconds=None
):
    """Reserve a whole batch atomically.

    Returns a claim token when the batch is new, or None when any part of
    the batch was already processed or is currently claimed.
    """

    result = _claim_batch(
        chat_id,
        message_ids,
        ttl_seconds,
        allow_partial=False
    )

    return result["token"] if result else None


def claim_new_messages(
    chat_id,
    message_ids,
    ttl_seconds=None
):
    """Reserve only the IDs that are not queued or actively claimed.

    Returns a dict with the claim token and reserved IDs, or None when
    every ID in the batch has already been handled. This lets a batch that
    contains a redelivered old message still process its new messages.
    """

    return _claim_batch(
        chat_id,
        message_ids,
        ttl_seconds,
        allow_partial=True
    )


def _remove_claim(token):

    if not token:
        return False

    with CLAIM_LOCK:

        claims = _prune_claims(_load_claims())

        remaining = [
            claim
            for claim in claims
            if claim.get("token") != token
        ]

        if len(remaining) == len(claims):

            _save_claims(claims, validate_existing=False)
            return False

        _save_claims(remaining, validate_existing=False)
        return True


def complete_claim(token):
    """Release a claim after the batch is durably stored in the queue."""

    return _remove_claim(token)


def release_claim(token):
    """Release a claim after failed processing so a retry is allowed."""

    return _remove_claim(token)


def refresh_claim(token, ttl_seconds=None):
    """Extend a live claim so long processing keeps its lease.

    Expired claims are pruned and never revived, so a lost lease cannot
    block a retry indefinitely.
    """

    if not token:
        return False

    ttl = _normalize_claim_ttl(ttl_seconds)

    with CLAIM_LOCK:

        claims = _prune_claims(_load_claims())

        for claim in claims:

            if claim.get("token") == token:

                claim["expires_at"] = time.time() + ttl

                try:
                    _save_claims(claims, validate_existing=False)
                except (OSError, ClaimsIOError) as error:
                    print(
                        f"[-] Could not refresh processing claim "
                        f"({type(error).__name__})."
                    )
                    return False

                return True

        try:
            _save_claims(claims, validate_existing=False)
        except (OSError, ClaimsIOError) as error:
            print(
                f"[-] Could not refresh processing claim "
                f"({type(error).__name__})."
            )

        return False


# -----------------------------------------
# QUEUE IDENTITY REVIEW / DRY-RUN RECONCILIATION
# -----------------------------------------

def _read_queue_entries_for_report(path=None):
    """Read queue entries for analysis without changing or rewriting them."""

    path = path or DATA_FILE

    if not os.path.exists(path):
        return []

    data = _read_storage_bytes(path, QueueIOError, "reply queue")

    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise QueueCorruptError(
            f"Reply queue is not readable JSON ({type(error).__name__}).",
            path=path
        )

    if not isinstance(parsed, list):
        raise QueueCorruptError(
            "Reply queue top-level value is not a list.",
            path=path
        )

    return parsed


def _normalize_identity_evidence(evidence):
    """Normalize explicit message-id -> chat-id evidence.

    Evidence must be supplied by an operator/import. The code never guesses a
    missing chat from message text, timestamps, an arbitrary default, or a
    non-unique message ID.
    """

    normalized = {}

    if not isinstance(evidence, dict):
        return normalized

    for message_id, chat_id in evidence.items():

        if not _is_usable_chat_id(chat_id):
            continue

        text_id = str(message_id)

        if text_id:
            normalized[text_id] = chat_id

    return normalized


def _identity_evidence_chat(item, evidence_by_id):
    """Return one explicit chat ID only if evidence covers every message ID."""

    message_ids = sorted(_collect_item_ids(item))

    if not message_ids:
        return None

    candidate_chats = {
        str(evidence_by_id[message_id])
        for message_id in message_ids
        if message_id in evidence_by_id
    }

    covered = [
        message_id
        for message_id in message_ids
        if message_id in evidence_by_id
    ]

    if len(candidate_chats) != 1 or len(covered) != len(message_ids):
        return None

    return next(iter(candidate_chats))


def queue_identity_report(entries=None, evidence=None):
    """Return a dry-run identity reconciliation report.

    No file is written. Records are classified as canonical, reconcilable
    only with explicit evidence, or requiring manual review. Reason strings
    never include message text.
    """

    if entries is None:
        entries = _read_queue_entries_for_report()

    evidence_by_id = _normalize_identity_evidence(evidence)

    report = {
        "total": len(entries),
        "canonical": 0,
        "reconcilable": 0,
        "manual_review": 0,
        "missing_chat_id": 0,
        "missing_message_ids": 0,
        "conflicting_evidence": 0,
        "details": []
    }

    for index, item in enumerate(entries):

        if not isinstance(item, dict):
            report["manual_review"] += 1
            report["details"].append({
                "entry": f"index:{index}",
                "status": "manual_review",
                "reason": "not_a_dictionary"
            })
            continue

        kind = _queue_identity_kind(item)
        detail = {
            "entry": _queue_entry_display_id(item, index),
            "message_ids": sorted(_collect_item_ids(item))
        }

        if kind == "canonical":
            report["canonical"] += 1
            detail.update({"status": "canonical"})
            report["details"].append(detail)
            continue

        if kind == "unusable":
            report["manual_review"] += 1
            report["missing_message_ids"] += 1
            detail.update({
                "status": "manual_review",
                "reason": "missing_message_ids"
            })
            report["details"].append(detail)
            continue

        # Ambiguous legacy record: a chat ID can be supplied only by explicit
        # evidence for every stored message ID, and the evidence must agree.
        message_ids = sorted(_collect_item_ids(item))
        candidate_chats = {
            str(evidence_by_id[message_id])
            for message_id in message_ids
            if message_id in evidence_by_id
        }
        suggested_chat_id = _identity_evidence_chat(item, evidence_by_id)

        if suggested_chat_id is not None:

            report["reconcilable"] += 1
            detail.update({
                "status": "reconcilable",
                "reason": "explicit_evidence",
                "suggested_chat_id": suggested_chat_id
            })
            report["details"].append(detail)
            continue

        report["manual_review"] += 1
        report["missing_chat_id"] += 1

        if len(candidate_chats) > 1:
            report["conflicting_evidence"] += 1
            reason = "conflicting_evidence"
        elif candidate_chats:
            reason = "incomplete_evidence"
        else:
            reason = "missing_chat_id"

        detail.update({
            "status": "manual_review",
            "reason": reason
        })
        report["details"].append(detail)

    return report


def reconcile_queue_entries(entries, evidence=None):
    """Return (updated_entries, report) without touching a file.

    Only entries classified as reconcilable are changed, by adding the
    explicit chat_id. Every original field is preserved. No records are
    removed or rewritten automatically.
    """

    report = queue_identity_report(entries, evidence=evidence)
    evidence_by_id = _normalize_identity_evidence(evidence)

    updated = []
    reconciled = 0

    for item in entries:

        if not isinstance(item, dict):
            updated.append(item)
            continue

        new_item = dict(item)

        if _queue_identity_kind(item) == "ambiguous":

            suggested_chat_id = _identity_evidence_chat(
                item,
                evidence_by_id
            )

            if suggested_chat_id is not None:

                new_item["chat_id"] = suggested_chat_id
                new_item["identity_reconciled_by"] = (
                    "explicit_message_id_evidence"
                )
                reconciled += 1

        updated.append(new_item)

    report["reconciled"] = reconciled
    return updated, report


def reconcile_queue_file(path=None, evidence=None, apply=False):
    """Analyze, and optionally rewrite, one queue file.

    Dry-run is the default. Apply mode first preserves the exact original
    bytes in a verified quarantine copy. This function is intentionally not
    called by startup or any production path; it is an operator tool for a
    copied file or an explicitly authorized migration.
    """

    path = path or DATA_FILE
    entries = _read_queue_entries_for_report(path)
    updated, report = reconcile_queue_entries(entries, evidence=evidence)
    report["path"] = path
    report["applied"] = False
    report["backup_path"] = None

    if not apply or report["reconciled"] == 0:
        return report

    data = _read_storage_bytes(path, QueueIOError, "reply queue")
    backup_path = _preserve_bytes(
        path,
        data,
        "premigration",
        QueuePreservationError
    )

    _write_replies_path(path, updated)

    report["applied"] = True
    report["backup_path"] = backup_path
    return report


# -----------------------------------------
# AUTO_REPLY DELIVERY REVIEW
# -----------------------------------------

def delivery_report(entries=None):
    """Report AUTO_REPLY delivery states without resending anything.

    pending means the record is durably persisted but no send was observed.
    sending means a send was started and its outcome is uncertain. sent is
    the only confirmed-delivery status. No status is changed here.
    """

    if entries is None:
        entries = load_replies()

    report = {
        "pending": 0,
        "sending": 0,
        "sent": 0,
        "send_failed": 0,
        "records": []
    }

    for index, item in enumerate(entries):

        if not isinstance(item, dict):
            continue

        if item.get("requires_human") is not False:
            continue

        status = item.get("status")
        category = None

        if status == "pending":
            category = "stranded_pending"
        elif status == "sending":
            category = "uncertain_sending"
        elif status == "send_failed":
            category = "send_failed"
        elif status == "sent":
            category = "sent"

        if category is None:
            continue

        if status in report:
            report[status] += 1

        report["records"].append({
            "entry": _queue_entry_display_id(item, index),
            "chat_id": item.get("chat_id"),
            "message_ids": sorted(_collect_item_ids(item)),
            "status": status,
            "category": category
        })

    report["stranded_pending"] = report["pending"]
    report["uncertain_sending"] = report["sending"]
    return report


def stranded_auto_replies(entries=None):
    """Return only AUTO_REPLY records requiring delivery review."""

    report = delivery_report(entries)
    return [
        record
        for record in report["records"]
        if record["category"] in (
            "stranded_pending",
            "uncertain_sending"
        )
    ]


# -----------------------------------------
# ADD SUGGESTION
# -----------------------------------------

def add_suggestion(
    incoming_message,
    reply,
    message_id=None,
    requires_human=True,
    chat_id=None,
    message_ids=None
):

    if not reply or not reply.strip():
        print("[-] Empty reply!")
        return None

    if not isinstance(message_ids, (list, tuple)):
        message_ids = []

    normalized_message_ids = _normalize_message_ids(message_ids)

    if message_id is not None and _is_scalar_id(message_id):

        text_message_id = str(message_id)

        if (
            text_message_id
            and text_message_id not in {
                str(existing_id)
                for existing_id in normalized_message_ids
            }
        ):

            normalized_message_ids.append(message_id)

    if not _is_usable_chat_id(chat_id):

        raise QueueSchemaError(
            "Refusing to create a queue entry without a usable chat_id.",
            path=DATA_FILE
        )

    if not normalized_message_ids:

        raise QueueSchemaError(
            "Refusing to create a queue entry without a message identity.",
            path=DATA_FILE
        )

    wanted_ids = {
        str(current_id)
        for current_id in normalized_message_ids
    }

    with QUEUE_LOCK:

        replies = load_replies()

        ambiguous_entries = []

        # Canonical duplicate detection. Legacy entries without chat_id are
        # never skipped: a matching ID stops automatic creation and asks for
        # operator review.
        for index, item in enumerate(replies):

            match = _queue_identity_match(item, chat_id, wanted_ids)

            if match == "exact":

                print(
                    "[-] One or more Telegram messages were already processed."
                )

                return None

            if match == "ambiguous":
                ambiguous_entries.append(
                    _queue_entry_display_id(item, index)
                )

        if ambiguous_entries:
            raise QueueIdentityError(
                "Reply queue contains an ambiguous legacy identity for "
                "this batch; operator review is required.",
                path=DATA_FILE,
                message_ids=normalized_message_ids,
                legacy_entry_ids=ambiguous_entries
            )

        suggestion = {

            "id": str(uuid.uuid4())[:8],

            "chat_id": chat_id,

            # حفظ سازگاری با نسخه قبلی
            "message_id": message_id,

            # شناسه تمام پیام‌های تجمیع‌شده
            "message_ids": normalized_message_ids,

            "incoming_message": incoming_message,
            "suggested_reply": reply,

            "requires_human": requires_human,

            "status": (
                "needs_review"
                if requires_human
                else "pending"
            ),

            "created_at": datetime.now().isoformat()
        }

        replies.append(suggestion)

        save_replies(replies, _skip_existing_validation=True)

    print("[+] Reply suggestion saved!")
    print(f"[+] Suggestion ID: {suggestion['id']}")

    print(
        f"[+] Saved message IDs: {len(normalized_message_ids)}"
    )

    return suggestion


# -----------------------------------------
# UPDATE STATUS
# -----------------------------------------

def update_status(reply_id, new_status):

    allowed_statuses = (
        "approved",
        "rejected",
        "sending",
        "sent",
        "send_failed"
    )

    if new_status not in allowed_statuses:
        print("[-] Invalid status!")
        return False

    with QUEUE_LOCK:

        replies = load_replies()

        for item in replies:

            if item.get("id") == reply_id:

                item["status"] = new_status

                item["updated_at"] = (
                    datetime.now().isoformat()
                )

                save_replies(replies, _skip_existing_validation=True)

                print(
                    f"[+] Status updated: {new_status}"
                )

                return True

    print("[-] Reply not found!")
    return False


# -----------------------------------------
# SHOW PENDING
# -----------------------------------------

def show_pending():

    with QUEUE_LOCK:
        replies = load_replies()

    pending = [
        item
        for item in replies
        if item.get("status") in (
            "pending",
            "needs_review"
        )
    ]

    if not pending:
        print("No pending replies.")
        return

    for item in pending:

        print("\n------------------------------")

        print("ID:", item.get("id"))
        print("Chat ID:", item.get("chat_id"))
        print("Incoming:", item.get("incoming_message"))
        print("Suggested:", item.get("suggested_reply"))
        print("Status:", item.get("status"))
