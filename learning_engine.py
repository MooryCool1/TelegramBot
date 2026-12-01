
import json
import os
import re
import threading
import uuid

from datetime import datetime, timedelta
from pathlib import Path


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
USERS_DIR = DATA_DIR / "users"

LEGACY_FILE = DATA_DIR / "learned_preferences.json"

MAX_PREFERENCE_LENGTH = 400
MAX_PREFERENCES = 200
BEHAVIOR_THRESHOLD = 3

PREF_LOCK = threading.RLock()
BEHAVIOR_LOCK = threading.RLock()

MAX_TRACKED_LEARNING_EVENTS = 500


class LearningPersistenceError(RuntimeError):
    """A preference or behavioral observation was not durably committed."""


def _effect_allowed(abort_check):
    """Return True only while the worker may commit more persistent state."""

    if not callable(abort_check):
        return True

    try:
        return bool(abort_check())
    except Exception:
        return False


EXPLICIT_KINDS = {"explicit"}
BEHAVIORAL_KINDS = {"behavioral", "uncertain"}

EXCLUSIVE_PREFERENCE_CATEGORIES = {
    "message_length",
    "emoji_usage",
    "tone",
    "conversation_style",
    "language",
    "addressing",
    "humor",
    "affection",
    "communication",
    "formality"
}

PREFERENCE_LABELS = {
    "message_length": "طول پاسخ",
    "emoji_usage": "ایموجی",
    "tone": "لحن",
    "conversation_style": "سبک گفتگو",
    "language": "زبان",
    "addressing": "نحوه خطاب",
    "humor": "شوخی",
    "affection": "ابراز محبت",
    "communication": "ارتباط",
    "formality": "رسمیت"
}

SECRET_PATTERN = re.compile(
    r"\b(?:password|passcode|passwd|api[\s_-]?key|secret|access token|private key|seed phrase|cvv|otp)\b|"
    r"\b(?:sk|pk|ghp|gho|ghs|xox[baprs])[-_][A-Za-z0-9_-]{8,}\b|"
    r"\b(?:\d[ -]?){13,19}\b|"
    r"(?:رمز|پسورد|پسوورد|کلمه عبور|کد ملی|شماره کارت|شماره حساب|کد تأیید|کد تایید|توکن|کلید خصوصی|عبارت بازیابی)",
    flags=re.IGNORECASE
)


# -----------------------------------------
# SMALL HELPERS
# -----------------------------------------

def _now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _safe_int(value, default=0):

    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value, default=0.0):

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value, minimum=0.0, maximum=1.0):

    return max(minimum, min(maximum, _safe_float(value, minimum)))


def _contains_secret(value):

    return isinstance(value, str) and bool(SECRET_PATTERN.search(value))


def _backup_corrupt_file(path):
    """Preserve corrupt JSON instead of replacing it with an empty file."""

    stamp = datetime.now().strftime("%Y%m%d%H%M%S")

    backup = path.with_name(
        f"{path.stem}.corrupt.{stamp}{path.suffix}"
    )

    counter = 1

    while backup.exists():

        backup = path.with_name(
            f"{path.stem}.corrupt.{stamp}.{counter}{path.suffix}"
        )
        counter += 1

    try:
        os.replace(path, backup)
        print(
            f"[-] Corrupt learning data backed up to {backup.name}."
        )
        return backup
    except OSError as error:
        print(
            f"[-] Could not back up learning data "
            f"({type(error).__name__})."
        )
        return None


# -----------------------------------------
# FILE PATHS
# -----------------------------------------

CHAT_ID_PATTERN = re.compile(r"^[0-9]{1,20}$")


def _validated_chat_id(chat_id):
    """Only accept Telegram-style numeric IDs in per-user paths."""

    if isinstance(chat_id, bool):
        raise ValueError("Invalid chat_id.")

    value = str(chat_id).strip()

    if not CHAT_ID_PATTERN.fullmatch(value):
        raise ValueError("Invalid chat_id.")

    return value


def _learning_file(chat_id=None):

    if chat_id is None:

        Path(DATA_DIR).mkdir(
            parents=True,
            exist_ok=True
        )

        return Path(LEGACY_FILE)

    user_dir = Path(USERS_DIR) / _validated_chat_id(chat_id)

    user_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return user_dir / "learned_preferences.json"


def _behavior_file(chat_id):

    user_dir = Path(USERS_DIR) / _validated_chat_id(chat_id)

    user_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return user_dir / "behavior_observations.json"


# -----------------------------------------
# NORMALIZATION
# -----------------------------------------

def _infer_kind(source, explicit_kind=None):

    if explicit_kind in (
        "explicit",
        "behavioral",
        "temporary",
        "uncertain"
    ):
        return explicit_kind

    source_value = str(source or "").casefold()

    if "behavior" in source_value:
        return "behavioral"

    if "temporary" in source_value:
        return "temporary"

    if "uncertain" in source_value:
        return "uncertain"

    return "explicit"


def _default_confidence(kind):

    if kind == "behavioral":
        return 0.6

    if kind == "temporary":
        return 0.75

    if kind == "uncertain":
        return 0.5

    return 0.9


def _parse_datetime(value):

    if not isinstance(value, str):
        return None

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None

    if parsed.tzinfo is not None:
        parsed = parsed.astimezone().replace(tzinfo=None)

    return parsed


def _normalize_preference(item):

    if not isinstance(item, dict):
        return None

    content = item.get("content")

    if not isinstance(content, str):
        content = item.get("instruction")

    if not isinstance(content, str):
        return None

    content = content.strip()

    if not content:
        return None

    source = item.get("source", "legacy")

    if not isinstance(source, str) or not source.strip():
        source = "legacy"

    kind = _infer_kind(source, item.get("kind"))

    confidence = item.get("confidence")

    if not isinstance(confidence, (int, float)):
        confidence = _default_confidence(kind)

    evidence_count = _safe_int(
        item.get("evidence_count", 1),
        1
    )

    if evidence_count < 1:
        evidence_count = 1

    created_at = item.get("created_at")

    if not isinstance(created_at, str) or not created_at.strip():
        created_at = _now_iso()

    updated_at = item.get("updated_at")

    if not isinstance(updated_at, str) or not updated_at.strip():
        updated_at = created_at

    status = item.get("status")

    if status not in ("active", "superseded", "expired", "removed"):
        status = "active"

    raw_expires_at = item.get("expires_at")

    has_expiry = raw_expires_at is not None and raw_expires_at != ""

    expires_at = raw_expires_at if has_expiry else None

    if status == "active" and has_expiry:

        expires = _parse_datetime(raw_expires_at)

        # A malformed expiry is not a permanent preference. Treat it as
        # invalid/expired while retaining the original value on disk.
        if expires is None or expires <= datetime.now():
            status = "expired"

    normalized = dict(item)

    normalized.update({
        "id": (
            str(item.get("id"))
            if item.get("id")
            else uuid.uuid4().hex[:12]
        ),
        "category": str(item.get("category", "general"))[:50],
        "content": content,
        "source": source[:40],
        "kind": kind,
        "confidence": _clamp(confidence),
        "evidence_count": evidence_count,
        "evidence": (
            str(item.get("evidence"))
            if isinstance(item.get("evidence"), str)
            else content
        ),
        "created_at": created_at,
        "updated_at": updated_at,
        "expires_at": expires_at,
        "status": status
    })

    if item.get("superseded_by") is not None:
        normalized["superseded_by"] = str(item.get("superseded_by"))

    source_event = item.get("source_event")

    if isinstance(source_event, str) and source_event.strip():
        normalized["source_event"] = source_event.strip()[:160]
    else:
        normalized.pop("source_event", None)

    return normalized


def preference_is_active(item):
    """Return True when a preference may be shown as current guidance."""

    if not isinstance(item, dict):
        return False

    if item.get("status") != "active":
        return False

    if _contains_secret(item.get("content")):
        return False

    if _contains_secret(item.get("evidence")):
        return False

    raw_expiry = item.get("expires_at")

    if raw_expiry not in (None, ""):

        expires_at = _parse_datetime(raw_expiry)

        if expires_at is None or expires_at <= datetime.now():
            return False

    return True


# -----------------------------------------
# LOAD PREFERENCES
# -----------------------------------------

def _read_preference_items(file_path):
    """Read either the legacy list or the legacy dict container."""

    if not file_path.exists():
        return []

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:

        print(
            f"[-] Learning data loading error "
            f"({type(error).__name__})."
        )

        _backup_corrupt_file(file_path)
        return []

    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        raw_items = data.get("preferences", [])
    else:
        _backup_corrupt_file(file_path)
        return []

    if not isinstance(raw_items, list):
        _backup_corrupt_file(file_path)
        return []

    preferences = []

    for item in raw_items:

        normalized = _normalize_preference(item)

        if normalized is not None:
            preferences.append(normalized)

    return preferences


def load_learned_preferences(chat_id=None):

    return _read_preference_items(
        _learning_file(chat_id)
    )


def load_active_preferences(chat_id=None):

    return [
        item
        for item in load_learned_preferences(chat_id)
        if preference_is_active(item)
    ]


# -----------------------------------------
# SAVE PREFERENCES
# -----------------------------------------

def _write_preferences(file_path, preferences, chat_id=None):

    temp_file = file_path.with_name(
        f"{file_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )

    try:

        clean_preferences = []

        for item in preferences:

            normalized = _normalize_preference(item)

            if normalized is not None:
                clean_preferences.append(normalized)

        if chat_id is None:

            existing = {}

            if file_path.exists():

                try:

                    with open(
                        file_path,
                        "r",
                        encoding="utf-8"
                    ) as file:

                        loaded = json.load(file)

                    if isinstance(loaded, dict):
                        existing = dict(loaded)

                except (OSError, json.JSONDecodeError):
                    pass

            payload = dict(existing)
            payload["version"] = 2
            payload["preferences"] = clean_preferences
            payload["updated_at"] = _now_iso()

        else:

            existing = None

            if file_path.exists():

                try:

                    with open(
                        file_path,
                        "r",
                        encoding="utf-8"
                    ) as file:

                        loaded = json.load(file)

                    if isinstance(loaded, dict):
                        existing = dict(loaded)

                except (OSError, json.JSONDecodeError):
                    pass

            if existing is not None:

                payload = dict(existing)
                payload["version"] = 2
                payload["preferences"] = clean_preferences
                payload["updated_at"] = _now_iso()

            else:
                payload = clean_preferences

        with open(
            temp_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                payload,
                file,
                ensure_ascii=False,
                indent=4
            )

        os.replace(
            temp_file,
            file_path
        )

        return True

    except (OSError, TypeError, ValueError) as error:

        print(
            f"[-] Learning data save error "
            f"({type(error).__name__})."
        )

        if temp_file.exists():

            try:
                temp_file.unlink()
            except OSError:
                pass

        return False


def save_learned_preferences(
    preferences,
    chat_id=None
):

    if isinstance(preferences, dict):
        preferences = preferences.get("preferences", [])

    if not isinstance(preferences, list):
        return False

    file_path = _learning_file(chat_id)

    with PREF_LOCK:
        return _write_preferences(file_path, preferences, chat_id)


# -----------------------------------------
# EXPLICIT PRIORITY HELPERS
# -----------------------------------------

def has_explicit_preference(chat_id, category=None):

    for item in load_learned_preferences(chat_id):

        if not preference_is_active(item):
            continue

        if item.get("kind") != "explicit":
            continue

        if category is None or item.get("category") == category:
            return True

    return False


# -----------------------------------------
# ADD PREFERENCE
# -----------------------------------------

def _save_preferences_or_raise(preferences, chat_id, abort_check):
    """Persist under PREF_LOCK without claiming an uncommitted success."""

    if not _effect_allowed(abort_check):
        return False

    if not save_learned_preferences(preferences, chat_id):
        raise LearningPersistenceError(
            "Learned preferences could not be persisted."
        )

    return True


def add_learned_preference(
    chat_id,
    category,
    content,
    source="explicit_feedback",
    confidence=None,
    evidence=None,
    kind=None,
    temporary=False,
    expires_at=None,
    correction=False,
    evidence_count=1,
    source_event=None,
    abort_check=None
):

    if not _effect_allowed(abort_check):
        return False

    if not isinstance(content, str):
        return False

    content = re.sub(r"\s+", " ", content).strip()

    if not content:
        return False

    content = content[:MAX_PREFERENCE_LENGTH]

    if _contains_secret(content):
        print("[-] Preference skipped: sensitive information.")
        return False

    category = str(category or "general").strip()[:50] or "general"

    if not isinstance(source, str) or not source.strip():
        source = "explicit_feedback"

    if temporary:
        kind = "temporary"
        source = "temporary_request"

    kind = _infer_kind(source, kind)

    if confidence is None:
        confidence = _default_confidence(kind)

    confidence = _clamp(confidence)

    if not isinstance(evidence, str) or not evidence.strip():
        evidence = content

    evidence = evidence.strip()[:500]

    if _contains_secret(evidence):
        print("[-] Preference skipped: sensitive information.")
        return False

    if kind == "temporary" and expires_at in (None, ""):

        expires_at = (
            datetime.now() + timedelta(hours=24)
        ).isoformat(timespec="seconds")

    elif expires_at is not None and _parse_datetime(expires_at) is None:

        # Malformed expiry must not become permanent. The normalized record
        # is inactive because its replacement timestamp is already past.
        expires_at = (
            datetime.now() - timedelta(seconds=1)
        ).isoformat(timespec="seconds")

    with PREF_LOCK:

        if not _effect_allowed(abort_check):
            return False

        preferences = load_learned_preferences(chat_id)

        if source_event:

            source_event = str(source_event)[:160]

            for item in preferences:

                if item.get("source_event") == source_event:
                    return True

        normalized_content = content.casefold()

        # Explicit guidance always wins over behavioral/uncertain guidance.
        if kind in BEHAVIORAL_KINDS:

            if has_explicit_preference(chat_id, category):
                return False

        for item in preferences:

            if not preference_is_active(item):
                continue

            if (
                item.get("category") != category
                or str(item.get("content", "")).strip().casefold()
                != normalized_content
            ):
                continue

            # Upgrade a behavioral duplicate when the user later states it
            # explicitly, rather than creating a contradictory second record.
            if kind == "explicit" and item.get("kind") != "explicit":

                item["kind"] = "explicit"
                item["source"] = source
                item["confidence"] = max(
                    _safe_float(item.get("confidence", 0)),
                    confidence
                )
                item["evidence"] = evidence
                item["evidence_count"] = max(
                    _safe_int(item.get("evidence_count", 1)),
                    _safe_int(evidence_count, 1)
                )
                item["expires_at"] = None
                item["status"] = "active"
                item["updated_at"] = _now_iso()

                return _save_preferences_or_raise(
                    preferences,
                    chat_id,
                    abort_check
                )

            item["confidence"] = max(
                _safe_float(item.get("confidence", 0)),
                confidence
            )

            item["evidence_count"] = max(
                _safe_int(item.get("evidence_count", 1)),
                _safe_int(evidence_count, 1)
            )

            if evidence:
                item["evidence"] = evidence

            item["updated_at"] = _now_iso()

            return _save_preferences_or_raise(
                preferences,
                chat_id,
                abort_check
            )

        now = _now_iso()
        new_id = uuid.uuid4().hex[:12]

        targets = []

        for item in preferences:

            if not preference_is_active(item):
                continue

            if item.get("category") != category:
                continue

            old_kind = item.get("kind", "explicit")

            if kind == "explicit":

                if old_kind in BEHAVIORAL_KINDS:
                    targets.append(item)
                elif (
                    category in EXCLUSIVE_PREFERENCE_CATEGORIES
                    or correction
                ):
                    targets.append(item)

            elif kind == "temporary":

                if old_kind in BEHAVIORAL_KINDS:
                    targets.append(item)

            # Uncertain observations never supersede confirmed guidance.

        for item in targets:

            item["status"] = "superseded"
            item["superseded_by"] = new_id
            item["updated_at"] = now

        new_preference = {
            "id": new_id,
            "category": category,
            "content": content,
            "source": source[:40],
            "kind": kind,
            "confidence": confidence,
            "evidence_count": max(1, _safe_int(evidence_count, 1)),
            "evidence": evidence,
            "created_at": now,
            "updated_at": now,
            "expires_at": expires_at,
            "status": "active"
        }

        if source_event:
            new_preference["source_event"] = source_event

        preferences.append(new_preference)

        return _save_preferences_or_raise(
            preferences,
            chat_id,
            abort_check
        )


# -----------------------------------------
# FORMAT PREFERENCES
# -----------------------------------------

def format_preferences_context(
    preferences=None,
    chat_id=None,
    max_chars=1200
):
    """Format active preferences with explicit guidance taking priority."""

    if preferences is None:
        preferences = load_learned_preferences(chat_id)

    if isinstance(preferences, dict):
        preferences = preferences.get("preferences", [])

    if not isinstance(preferences, list):
        return ""

    try:
        max_chars = int(max_chars)
    except (TypeError, ValueError):
        max_chars = 1200

    if max_chars <= 0:
        return ""

    normalized = []

    for item in preferences:

        current = _normalize_preference(item)

        if current is not None and preference_is_active(current):
            normalized.append(current)

    if not normalized:
        return ""

    explicit_categories = {
        item.get("category")
        for item in normalized
        if item.get("kind") == "explicit"
    }

    temporary_categories = {
        item.get("category")
        for item in normalized
        if item.get("kind") == "temporary"
    }

    visible = []

    for item in normalized:

        category = item.get("category")
        kind = item.get("kind")

        if kind in BEHAVIORAL_KINDS and category in explicit_categories:
            continue

        if kind == "uncertain" and category in temporary_categories:
            continue

        visible.append(item)

    def sort_key(item):

        kind = item.get("kind")

        priority = {
            "explicit": 0,
            "temporary": 1,
            "behavioral": 2,
            "uncertain": 3
        }.get(kind, 4)

        return (
            priority,
            -_safe_float(item.get("confidence", 0)),
            str(item.get("updated_at", ""))
        )

    visible.sort(key=sort_key)

    lines = []

    for item in visible[:12]:

        category = item.get("category", "general")
        label = PREFERENCE_LABELS.get(category, "ترجیح")
        kind = item.get("kind")

        if kind == "behavioral":
            label += " (رفتاری، نامطمئن)"
        elif kind == "uncertain":
            label += " (نامطمئن)"
        elif kind == "temporary":
            label += " (موقت)"

        line = f"- {label}: {item.get('content', '')}"

        if lines and len("\n".join(lines + [line])) > max_chars:
            break

        if not lines and len(line) > max_chars:
            line = line[:max_chars]

        lines.append(line)

    return "\n".join(lines)


# -----------------------------------------
# REMOVE / CLEAR
# -----------------------------------------

def remove_learned_preference(
    chat_id,
    index
):

    if not isinstance(index, int):
        return False

    # Read, modify, and write must be one transaction. Loading outside the
    # lock allowed a concurrent add to be overwritten by the stale list.
    with PREF_LOCK:

        preferences = load_learned_preferences(chat_id)

        if index < 0 or index >= len(preferences):
            return False

        preferences.pop(index)

        return save_learned_preferences(
            preferences,
            chat_id
        )


def clear_learned_preferences(chat_id):

    with PREF_LOCK:
        return save_learned_preferences(
            [],
            chat_id
        )


# -----------------------------------------
# BEHAVIOR OBSERVATIONS
# -----------------------------------------

def _default_behavior():

    return {
        "version": 2,
        "humor_positive": 0,
        "seen": [],
        "observations": {},
        "processed_events": [],
        "pending_event": None
    }


def _load_behavior_observations(chat_id):

    file_path = _behavior_file(chat_id)

    if not file_path.exists():
        return _default_behavior()

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:

        print(
            f"[-] Behavior loading error ({type(error).__name__})."
        )

        _backup_corrupt_file(file_path)
        return _default_behavior()

    if not isinstance(data, dict):
        _backup_corrupt_file(file_path)
        return _default_behavior()

    seen = data.get("seen", [])

    if not isinstance(seen, list):
        seen = []

    observations = data.get("observations", {})

    if not isinstance(observations, dict):
        observations = {}

    processed_events = data.get("processed_events", [])

    if not isinstance(processed_events, list):
        processed_events = []

    processed_events = [
        value
        for value in processed_events
        if isinstance(value, str) and value.strip()
    ][-MAX_TRACKED_LEARNING_EVENTS:]

    pending_event = data.get("pending_event")

    if not isinstance(pending_event, str) or not pending_event.strip():
        pending_event = None

    return {
        **data,
        "version": 2,
        "humor_positive": max(
            0,
            _safe_int(data.get("humor_positive", 0))
        ),
        "seen": seen[-200:],
        "observations": observations,
        "processed_events": processed_events,
        "pending_event": pending_event
    }


def _save_behavior_observations(chat_id, data):

    file_path = _behavior_file(chat_id)

    temp_file = file_path.with_name(
        f"{file_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )

    try:

        with open(
            temp_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=4
            )

        os.replace(
            temp_file,
            file_path
        )

        return True

    except (OSError, TypeError, ValueError) as error:

        print(
            f"[-] Behavior save error ({type(error).__name__})."
        )

        if temp_file.exists():

            try:
                temp_file.unlink()
            except OSError:
                pass

        return False


def _save_behavior_or_raise(chat_id, data, abort_check):
    """Persist behavior observations only when still authorized."""

    if not _effect_allowed(abort_check):
        return False

    if not _save_behavior_observations(chat_id, data):
        raise LearningPersistenceError(
            "Behavioral observations could not be persisted."
        )

    return True


def _mark_behavior_event_processed(observations, event_key):
    """Mark an already-counted event complete without duplicating history."""

    if not event_key:
        return

    processed = observations.setdefault("processed_events", [])

    if event_key not in processed:
        processed.append(event_key)

    observations["processed_events"] = (
        processed[-MAX_TRACKED_LEARNING_EVENTS:]
    )
    observations["pending_event"] = None


def _finalize_behavior_event(
    chat_id,
    observations,
    event_key,
    abort_check
):
    """Resolve a counted observation and clear its durable pending marker.

    Returns True/False using the existing learned-preference convention, or
    None when the worker was cancelled before the decision was committed.
    """

    if not _effect_allowed(abort_check):
        return None

    if has_explicit_preference(chat_id, "humor"):

        print(
            "[-] Explicit humor preference takes priority over behavior."
        )

        observations["humor_positive"] = 0
        _mark_behavior_event_processed(observations, event_key)

        if not _save_behavior_or_raise(
            chat_id,
            observations,
            abort_check
        ):
            return None

        return False

    if observations["humor_positive"] >= BEHAVIOR_THRESHOLD:

        count = observations["humor_positive"]

        confidence = min(0.85, 0.55 + count * 0.1)

        added = add_learned_preference(
            chat_id,
            "humor",
            "مخاطب به شوخی و جوک واکنش مثبت نشان می‌دهد.",
            source="behavior_observation",
            confidence=confidence,
            evidence=f"{count} positive humor reactions",
            evidence_count=count,
            source_event=event_key,
            abort_check=abort_check
        )

        if not _effect_allowed(abort_check):
            return None

        observations["humor_positive"] = 0
        _mark_behavior_event_processed(observations, event_key)

        if not _save_behavior_or_raise(
            chat_id,
            observations,
            abort_check
        ):
            return None

        if added:
            print("[+] Learned new behavioral preference.")

        return True

    if event_key:

        _mark_behavior_event_processed(observations, event_key)

        if not _save_behavior_or_raise(
            chat_id,
            observations,
            abort_check
        ):
            return None

    return True


def learn_from_behavior(
    incoming_message,
    history,
    chat_id,
    event_key=None,
    abort_check=None
):

    if not _effect_allowed(abort_check):
        return False

    if not history:
        return False

    positive_reactions = (
        "باحال بود", "خندیدم", "عالی بود",
        "خوب بود", "😂", "🤣", "خخخ", "ههه"
    )

    message = incoming_message.casefold()

    if not any(word in message for word in positive_reactions):
        return False

    with BEHAVIOR_LOCK:

        if not _effect_allowed(abort_check):
            return False

        my_message_index = None

        for index in range(len(history) - 1, -1, -1):

            if history[index].get("sender") == "me":
                my_message_index = index
                break

        if my_message_index is None:
            return False

        previous_messages = history[:my_message_index]

        requested_humor = any(
            any(
                word in item.get("text", "").casefold()
                for word in ("جوک", "شوخی", "بخندیم")
            )
            for item in previous_messages
            if item.get("sender") == "partner"
        )

        if not requested_humor:
            return False

        observations = _load_behavior_observations(chat_id)

        event_key = str(event_key)[:160] if event_key else None

        # A previous observation may have been persisted just before a crash
        # or cancellation. Resolve that event before checking or counting the
        # current one so a later event can never overwrite or strand it.
        pending_event = observations.get("pending_event")

        if pending_event:

            if pending_event in observations["processed_events"]:

                observations["pending_event"] = None

                if not _save_behavior_or_raise(
                    chat_id,
                    observations,
                    abort_check
                ):
                    return False

            else:

                outcome = _finalize_behavior_event(
                    chat_id,
                    observations,
                    pending_event,
                    abort_check
                )

                if outcome is None:
                    return False

                if event_key == pending_event:
                    return outcome

        if event_key and event_key in observations["processed_events"]:
            return False

        seen_id = history[my_message_index].get("message_id")

        if seen_id in observations["seen"]:
            return False

        if not _effect_allowed(abort_check):
            return False

        observations["seen"].append(seen_id)
        observations["humor_positive"] += 1

        if event_key:
            observations["pending_event"] = event_key

        humor = observations["observations"].setdefault("humor", {})
        humor["positive"] = observations["humor_positive"]
        humor["updated_at"] = _now_iso()

        if not _save_behavior_or_raise(
            chat_id,
            observations,
            abort_check
        ):
            return False

        print(
            f"[+] Behavioral observation: positive humor "
            f"({observations['humor_positive']}/{BEHAVIOR_THRESHOLD})"
        )

        outcome = _finalize_behavior_event(
            chat_id,
            observations,
            event_key,
            abort_check
        )

        if outcome is None:
            return False

        return outcome


# -----------------------------------------
# LEARN FROM MESSAGE
# -----------------------------------------

CORRECTION_PATTERN = re.compile(
    r"(?:^|\b)(?:actually|in fact|correction|i switched|i changed|i moved|no longer|now i|these days|instead)(?:\b|$)|"
    r"(?:در واقع|در حقیقت|اشتباه گفتم|ببخشید|نه،|دیگه|اکنون|الان|به جای|تغییر کردم|سوئیچ کردم|مهاجرت کردم)",
    flags=re.IGNORECASE
)

TEMPORARY_PATTERN = re.compile(
    r"(?:^|\b)(?:just this once|this once|one time only|"
    r"only for this message|only for this reply|for this message|"
    r"for this reply|this time|just for now|for now|today only|"
    r"temporarily)(?:\b|$)|"
    r"(?:فقط این بار|همین یک بار|فقط یک بار|فقط برای این پیام|"
    r"فقط برای این پاسخ|این بار|فقط برای امروز|برای امروز|"
    r"فعلا|موقتا|موقتاً)",
    flags=re.IGNORECASE
)

ONE_TIME_TEMPORARY_PATTERN = re.compile(
    r"(?:^|\b)(?:just this once|this once|one time only|"
    r"only for this message|only for this reply|for this message|"
    r"for this reply)(?:\b|$)|"
    r"(?:فقط این بار|همین یک بار|فقط یک بار|فقط برای این پیام|"
    r"فقط برای این پاسخ)",
    flags=re.IGNORECASE
)

QUOTED_SEGMENT_PATTERN = re.compile(
    r'"[^"\n]{8,}"|“[^”\n]{8,}”|‘[^’\n]{8,}’|«[^»\n]{8,}»|'
    r"(?<!\w)'[^'\n]{8,}'(?!\w)"
)

REPORTED_SPEECH_PATTERN = re.compile(
    r"\b(?:he|she|they|someone|somebody)\s+"
    r"(?:said|says|told\s+me|asked|replied|wrote|texted)\b|"
    r"\bmy\s+(?:friend|brother|sister|mother|father|mom|dad|"
    r"parent|parents|wife|husband|son|daughter|boss|colleague|"
    r"coworker|co-worker|roommate|relative|partner)\s+(?:said|says|"
    r"told\s+me|asked|replied|wrote|texted)\b|"
    r"\b(?:i|we)\s+(?:said|told|asked)\b|"
    r"(?:گفت|گفته|میگه|می‌گه|پرسید|به\s+من\s+گفت)",
    flags=re.IGNORECASE
)

ONE_TIME_EXPIRY_MINUTES = 30


def _strip_quoted_segments(message):
    """Remove quoted speech so another person's words are not learned."""

    return QUOTED_SEGMENT_PATTERN.sub(" ", message)


def _looks_like_reported_speech(message):

    return bool(REPORTED_SPEECH_PATTERN.search(message))

UNCERTAIN_PATTERN = re.compile(
    r"(?:^|\b)(?:i think|maybe|probably|perhaps|not sure)(?:\b|$)|"
    r"(?:فکر کنم|شاید|احتمالا|احتمالاً|مطمئن نیستم)",
    flags=re.IGNORECASE
)


def learn_from_message(
    incoming_message,
    history=None,
    chat_id=None,
    event_key=None,
    abort_check=None
):

    if not _effect_allowed(abort_check):
        return False

    if chat_id is None:

        print(
            "[-] Learning skipped: chat_id is required."
        )

        return False

    if not isinstance(incoming_message, str):
        return False

    message = incoming_message.strip()

    if not message or len(message) > 1000:
        return False

    message = re.sub(r"\s+", " ", message)

    if _contains_secret(message):
        print("[-] Learning skipped: sensitive information.")
        return False

    if _looks_like_reported_speech(message):
        print("[-] Learning skipped: reported speech.")
        return False

    analysis_message = re.sub(
        r"\s+",
        " ",
        _strip_quoted_segments(message)
    ).strip()

    if not analysis_message:
        return False

    quoted_removed = analysis_message != message

    correction = bool(CORRECTION_PATTERN.search(analysis_message))
    temporary = bool(TEMPORARY_PATTERN.search(analysis_message))
    uncertain = bool(UNCERTAIN_PATTERN.search(analysis_message))
    one_time = bool(
        temporary and ONE_TIME_TEMPORARY_PATTERN.search(analysis_message)
    )

    temporary_expires_at = None

    if one_time:
        temporary_expires_at = (
            datetime.now()
            + timedelta(minutes=ONE_TIME_EXPIRY_MINUTES)
        ).isoformat(timespec="seconds")

    rules = (

        (
            r"\b(?:don't|do not|dislike|hate)\s+(?:like\s+)?(?:short|brief)\s+(?:answers?|replies?|responses?)\b",
            "message_length",
            "مخاطب پاسخ‌های کوتاه را نمی‌پسندد."
        ),

        (
            r"\b(?:don't|do not|dislike|hate)\s+(?:like\s+)?(?:detailed|long)\s+(?:answers?|replies?|responses?)\b",
            "message_length",
            "مخاطب پاسخ‌های مفصل را نمی‌پسندد."
        ),

        (
            r"\b(?:don't|do not|dislike|hate)\s+(?:like\s+)?formal(?:\s+tone)?\b",
            "tone",
            "مخاطب لحن رسمی را نمی‌پسندد."
        ),

        (
            r"\b(?:don't|do not|dislike|hate)\s+(?:like\s+)?casual(?:\s+tone)?\b",
            "tone",
            "مخاطب لحن خودمانی را نمی‌پسندد."
        ),

        (
            r"(?:کوتاه(?:تر)?|مختصرتر)\s+(?:جواب بده|پاسخ بده|حرف بزن)|"
            r"\b(?:keep (?:it|replies|answers) short|be brief|short (?:answers?|replies?|responses?))\b",
            "message_length",
            "مخاطب پاسخ‌های کوتاه و مختصر را ترجیح می‌دهد."
        ),

        (
            r"(?:مفصل(?:تر)?|با جزئیات بیشتر)\s+(?:جواب بده|پاسخ بده|توضیح بده)|"
            r"\b(?:give me (?:more )?detail|detailed (?:answers?|replies?|responses?)|longer (?:answers?|replies?|responses?))\b",
            "message_length",
            "مخاطب پاسخ‌های مفصل و دارای جزئیات را ترجیح می‌دهد."
        ),

        (
            r"(?:ایموجی|شکلک)\s+(?:نذار|استفاده نکن|نفرست)|"
            r"\b(?:no|don't use|do not use|stop using|without)\s+emojis?\b|"
            r"\b(?:don't|do not|hate)\s+(?:like\s+)?emojis?\b|"
            r"\bprefer\s+(?:no|without)\s+emojis?\b",
            "emoji_usage",
            "مخاطب پاسخ بدون ایموجی را ترجیح می‌دهد."
        ),

        (
            r"(?:ایموجی|شکلک)\s+(?:بذار|استفاده کن|بفرست)|"
            r"\b(?:use|more)\s+emojis?\b|"
            r"\b(?:i\s+)?(?:like|love)\s+emojis?\b",
            "emoji_usage",
            "مخاطب استفاده از ایموجی را ترجیح می‌دهد."
        ),

        (
            r"(?:رسمی(?:تر)?|مودبانه‌تر)\s+(?:حرف بزن|جواب بده|پاسخ بده)|"
            r"\b(?:be (?:more )?formal|formal tone|formally)\b|"
            r"\b(?:i\s+)?(?:prefer|like)\s+(?:a\s+)?formal(?:\s+tone)?\b",
            "tone",
            "مخاطب لحن رسمی‌تر را ترجیح می‌دهد."
        ),

        (
            r"(?:خودمونی‌تر|صمیمی‌تر|راحت‌تر)\s+(?:حرف بزن|جواب بده|پاسخ بده)|"
            r"\b(?:be (?:more )?casual|casual tone|talk casually)\b|"
            r"\b(?:i\s+)?(?:prefer|like)\s+(?:a\s+)?casual(?:\s+tone)?\b",
            "tone",
            "مخاطب لحن خودمانی و صمیمی را ترجیح می‌دهد."
        ),

        (
            r"(?:تکرار نکن|اینقدر تکرار نکن|حرف(?:‌| )تکراری نزن)|"
            r"\b(?:don't repeat|do not repeat|stop repeating)\b",
            "conversation_style",
            "مخاطب از تکرار عبارت‌ها و پاسخ‌های قبلی خوشش نمی‌آید."
        ),

        (
            r"(?:فارسی\s+(?:جواب بده|حرف بزن)|به فارسی صحبت کن)|"
            r"\b(?:reply|answer|speak)\s+in\s+(?:Persian|Farsi)\b",
            "language",
            "مخاطب پاسخ فارسی را ترجیح می‌دهد."
        ),

        (
            r"\b(?:reply|answer|speak)\s+in\s+English\b",
            "language",
            "مخاطب پاسخ انگلیسی را ترجیح می‌دهد."
        ),

        (
            r"(?:منو|من را)\s+با\s+(.+?)\s+(?:صدا نکن|خطاب نکن)|"
            r"\b(?:don't|do not|stop)\s+call(?:ing)?\s+me\s+(.+)$",
            "addressing",
            None
        ),

        (
            r"(?:وقتی\s+.+?،?\s*)?(?:شوخی نکن|کمتر شوخی کن|جدی‌تر باش)|"
            r"\b(?:don't joke|do not joke|less joking|be serious)\b",
            "humor",
            "مخاطب هنگام ناراحتی یا در مکالمه جدی، شوخی کمتر و لحن جدی را ترجیح می‌دهد."
        ),

        (
            r"(?:بیشتر شوخی کن|شوخ(?:‌| )طبع‌تر باش)|"
            r"\b(?:joke more|be funnier)\b",
            "humor",
            "مخاطب لحن شوخ‌طبعانه‌تری را ترجیح می‌دهد."
        ),

        (
            r"\b(?:don't|do not|dislike|hate)\s+(?:like\s+)?jokes?\b",
            "humor",
            "مخاطب شوخی و جوک را نمی‌پسندد."
        ),

        (
            r"\b(?:i\s+)?(?:like|love|enjoy)\s+jokes?\b",
            "humor",
            "مخاطب شوخی و جوک را دوست دارد."
        )
    )

    for pattern, category, content in rules:

        match = re.search(
            pattern,
            analysis_message,
            flags=re.IGNORECASE
        )

        if not match:
            continue

        if content is None:

            requested_term = match.group(1).strip()

            content = (
                f"مخاطب نمی‌خواهد با عبارت "
                f"«{requested_term}» خطاب شود."
            )

        source = (
            "temporary_request"
            if temporary
            else "uncertain"
            if uncertain
            else "explicit_feedback"
        )

        kind = (
            "temporary"
            if temporary
            else "uncertain"
            if uncertain
            else "explicit"
        )

        result = add_learned_preference(
            chat_id,
            category,
            content,
            source=source,
            confidence=0.55 if uncertain else 0.85,
            evidence=message,
            kind=kind,
            temporary=temporary,
            expires_at=temporary_expires_at,
            correction=correction,
            source_event=event_key,
            abort_check=abort_check
        )

        if result:

            print(
                f"[+] Learned preference for chat {chat_id}: "
                f"{category}"
            )

        return result

    if quoted_removed:
        # The only preference-like text was inside someone else's quotation.
        return False

    return learn_from_behavior(
        message,
        history,
        chat_id,
        event_key=event_key,
        abort_check=abort_check
    )
