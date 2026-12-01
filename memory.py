
import hashlib
import json
import os
import re
import threading
import uuid

from datetime import datetime
from pathlib import Path


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent
USERS_DIR = BASE_DIR / "data" / "users"

MEMORY_VERSION = 2
MAX_CONTENT_LENGTH = 500
MAX_EVIDENCE_LENGTH = 500
MAX_MEMORIES = 250
MAX_ACTIVE_MEMORIES = 120

# A process-local lock protects read-modify-write operations. The files
# themselves are replaced atomically so a crash cannot leave a half-written
# JSON document.
MEMORY_LOCK = threading.RLock()


class MemoryPersistenceError(RuntimeError):
    """A memory update was not durably committed."""


def _effect_allowed(abort_check):
    """Return True only while the worker may commit more persistent state."""

    if not callable(abort_check):
        return True

    try:
        return bool(abort_check())
    except Exception:
        return False


# -----------------------------------------
# CATEGORIES
# -----------------------------------------

ALLOWED_CATEGORIES = {
    "preferred_name",
    "personal_fact",
    "preference",
    "interest",
    "important_event",
    "plan_goal",
    "conversation_context",
    "communication_preference",
    "correction"
}

CATEGORY_ALIASES = {
    "fact": "personal_fact",
    "personal": "personal_fact",
    "profile": "personal_fact",
    "hobby": "interest",
    "hobbies": "interest",
    "goal": "plan_goal",
    "goals": "plan_goal",
    "plan": "plan_goal",
    "event": "important_event",
    "context": "conversation_context",
    "communication": "communication_preference",
    "preferences": "preference",
    "important": "important_event"
}

CATEGORY_IMPORTANCE = {
    "preferred_name": 0.95,
    "personal_fact": 0.80,
    "communication_preference": 0.80,
    "plan_goal": 0.75,
    "important_event": 0.75,
    "correction": 0.85,
    "preference": 0.65,
    "interest": 0.55,
    "conversation_context": 0.45
}

CATEGORY_LABELS = {
    "preferred_name": "نحوه خطاب",
    "personal_fact": "واقعیت شخصی",
    "preference": "ترجیح",
    "interest": "علاقه",
    "important_event": "رویداد مهم",
    "plan_goal": "برنامه یا هدف",
    "conversation_context": "زمینه گفتگو",
    "communication_preference": "ترجیح ارتباطی",
    "correction": "اصلاح"
}

ALWAYS_RELEVANT = {
    "preferred_name",
    "communication_preference"
}

# These subjects describe mutually exclusive current facts. A newer value
# supersedes the old value but the old record stays in the file.
EXCLUSIVE_SUBJECTS = {
    "work_stack",
    "job_role",
    "location",
    "origin",
    "birthday",
    "favorite_food",
    "favorite_music",
    "favorite_book",
    "favorite_movie",
    "learning_topic",
    "studies",
    "beverage",
    "vehicle",
    "pet",
    "housing"
}


# -----------------------------------------
# SENSITIVE INFORMATION
# -----------------------------------------

SENSITIVE_PATTERNS = (
    r"\b(?:password|passcode|passwd|api[\s_-]?key|secret|access token|private key|seed phrase|cvv|otp|one[\s-]?time code)\b",
    r"\b(?:credit card|debit card|bank account|card number|routing number|iban|ssn|social security number)\b",
    r"\b(?:sk|pk|ghp|gho|ghs|xox[baprs])[-_][A-Za-z0-9_-]{8,}\b",
    r"\b(?:\d[ -]?){13,19}\b",
    r"\bmy\s+(?:religion|faith|health|diagnosis|sexual orientation|ethnicity|race)\s+(?:is|was)\b",
    r"\bi(?:'m| am)\s+(?:a\s+|an\s+)?(?:muslim|christian|jewish|hindu|atheist|gay|lesbian|bisexual|transgender|autistic|disabled|depressed|bipolar|man|woman|male|female)\b",
    r"\bi(?:'m| am)\s+\d{1,3}\s+years?\s+old\b",
    r"\bi have\s+(?:cancer|hiv|diabetes|depression|bipolar disorder|a disability)\b",
    r"\bi\s+(?:converted|belong)\s+to\s+(?:islam|christianity|judaism|hinduism|atheism)\b",
    r"(?:رمز|پسورد|پسوورد|کلمه عبور|کد ملی|شماره کارت|شماره حساب|کد تأیید|کد تایید|توکن|کلید خصوصی|عبارت بازیابی)",
    r"(?:مذهب|دین|بیماری|گرایش جنسی|قومیت)\s+من\b",
    r"من\s+(?:مسلمان|مسیحی|یهودی|هندو|بی[\s‌-]?خدا|همجنس[\s‌-]?گرا|ترنس|معلول|افسرده)\s+(?:هستم|ام)\b"
)


def contains_sensitive_data(value):
    """Return True for credentials and sensitive self-characteristics.

    The check is deliberately conservative. Automatic memory extraction
    skips the whole message rather than storing a partial safe fragment.
    """

    if not isinstance(value, str):
        return False

    text = value.casefold()

    for pattern in SENSITIVE_PATTERNS:

        if re.search(pattern, text, flags=re.IGNORECASE):
            return True

    return False


# -----------------------------------------
# SMALL HELPERS
# -----------------------------------------

def _now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _file_iso(path):

    try:
        return datetime.fromtimestamp(
            path.stat().st_mtime
        ).isoformat(timespec="seconds")
    except OSError:
        return _now_iso()


def _safe_float(value, default=0.0):

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value, minimum=0.0, maximum=1.0):

    return max(minimum, min(maximum, _safe_float(value, minimum)))


def _default_data(chat_id):

    return {
        "version": MEMORY_VERSION,
        "chat_id": str(chat_id),
        "memories": []
    }


def _backup_corrupt_file(path):
    """Move an unreadable JSON file aside instead of overwriting it."""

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
            f"[-] Corrupt memory backed up to {backup.name}."
        )
        return backup
    except OSError as error:
        print(
            f"[-] Could not back up corrupt memory "
            f"({type(error).__name__})."
        )
        return None


# -----------------------------------------
# FILE PATH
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


def get_memory_file(chat_id):

    user_dir = Path(USERS_DIR) / _validated_chat_id(chat_id)

    user_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return user_dir / "memory.json"


# -----------------------------------------
# NORMALIZATION
# -----------------------------------------

def normalize_category(category):

    if not isinstance(category, str):
        return "conversation_context"

    value = category.strip().casefold()

    value = CATEGORY_ALIASES.get(value, value)

    if value in ALLOWED_CATEGORIES:
        return value

    return value[:60] or "conversation_context"


def _default_confidence(source, category):

    source_value = str(source or "").casefold()

    if "correction" in source_value:
        return 0.9

    if "behavior" in source_value:
        return 0.6

    if "legacy" in source_value:
        return 0.6

    if category in ("preferred_name", "personal_fact", "communication_preference"):
        return 0.85

    return 0.75


def calculate_importance(
    category,
    source="explicit",
    content=""
):
    """Small, explainable importance score in the 0.2-1.0 range."""

    category = normalize_category(category)

    score = CATEGORY_IMPORTANCE.get(category, 0.45)

    source_value = str(source or "").casefold()

    if "correction" in source_value:
        score += 0.1
    elif "explicit" in source_value:
        score += 0.05
    elif "behavior" in source_value:
        score -= 0.1

    if isinstance(content, str) and len(content.strip()) >= 60:
        score += 0.03

    return round(max(0.2, min(1.0, score)), 3)


def compute_importance(category, source="explicit", content=""):
    """Compatibility/public alias for calculate_importance."""

    return calculate_importance(category, source, content)


def _normalize_item(item, fallback_time=None):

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

    category = normalize_category(
        item.get("category", "conversation_context")
    )

    source = item.get("source", "legacy")

    if not isinstance(source, str) or not source.strip():
        source = "legacy"

    created_at = item.get("created_at")

    if not isinstance(created_at, str) or not created_at.strip():
        created_at = fallback_time or _now_iso()

    updated_at = item.get("updated_at")

    if not isinstance(updated_at, str) or not updated_at.strip():
        updated_at = created_at

    master = dict(item)

    master.update({
        "id": (
            str(item.get("id"))
            if item.get("id")
            else uuid.uuid4().hex[:12]
        ),
        "category": category,
        "content": content,
        "source": source[:40],
        "importance": _clamp(
            item.get(
                "importance",
                calculate_importance(category, source, content)
            ),
            0.0,
            1.0
        ),
        "confidence": _clamp(
            item.get(
                "confidence",
                _default_confidence(source, category)
            ),
            0.0,
            1.0
        ),
        "evidence": (
            str(item.get("evidence"))
            if isinstance(item.get("evidence"), str)
            else content
        ),
        "created_at": created_at,
        "updated_at": updated_at,
        "last_relevant_at": (
            item.get("last_relevant_at")
            if isinstance(item.get("last_relevant_at"), str)
            else None
        )
    })

    source_event = item.get("source_event")

    if isinstance(source_event, str) and source_event.strip():
        master["source_event"] = source_event.strip()[:160]
    else:
        master.pop("source_event", None)

    status = item.get("status")

    if status in ("active", "superseded", "archived", "uncertain", "removed"):
        master["status"] = status
    elif item.get("superseded_by"):
        master["status"] = "superseded"
    else:
        master["status"] = "active"

    for field in ("superseded_by", "superseded_at", "subject"):

        value = item.get(field)

        if value is not None:
            master[field] = value

    # Older records often had no subject. Infer one non-destructively so a
    # later correction targets the right fact instead of every same-category
    # record.
    if not master.get("subject"):

        inferred_subject = _infer_subject(category, content)

        if inferred_subject:
            master["subject"] = inferred_subject

    return master


def _normalize_data(chat_id, data):

    if isinstance(data, list):

        base = _default_data(chat_id)
        raw_items = data
        fallback = None

    elif isinstance(data, dict):

        base = dict(data)
        raw_items = data.get("memories", [])
        fallback = (
            data.get("created_at")
            if isinstance(data.get("created_at"), str)
            else None
        )

    else:

        base = _default_data(chat_id)
        raw_items = []
        fallback = None

    if not isinstance(raw_items, list):
        raw_items = []

    memories = []

    for item in raw_items:

        normalized = _normalize_item(item, fallback)

        if normalized is not None:
            memories.append(normalized)

    base["version"] = MEMORY_VERSION
    base["chat_id"] = str(chat_id)
    base["memories"] = memories

    return base


# -----------------------------------------
# LOAD MEMORY
# -----------------------------------------

def load_memory(chat_id):

    memory_file = get_memory_file(chat_id)

    if not memory_file.exists():
        return _default_data(chat_id)

    try:

        with open(
            memory_file,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:

        print(
            f"[-] Could not load memory for chat {chat_id} "
            f"({type(error).__name__})."
        )

        _backup_corrupt_file(memory_file)
        return _default_data(chat_id)

    if not isinstance(data, (dict, list)):

        print(
            f"[-] Invalid memory format for chat {chat_id}."
        )

        _backup_corrupt_file(memory_file)
        return _default_data(chat_id)

    normalized = _normalize_data(chat_id, data)

    if isinstance(data, dict) and (
        "memories" not in data
        or not isinstance(data.get("memories"), list)
    ):
        # This is not a valid memory document. Preserve the original
        # before returning a recoverable empty structure.
        _backup_corrupt_file(memory_file)

    return normalized


# -----------------------------------------
# SAVE MEMORY
# -----------------------------------------

def save_memory(chat_id, data):

    # Accept the old list-only shape as well as the current document shape.
    if isinstance(data, list):
        data = {
            "version": MEMORY_VERSION,
            "chat_id": str(chat_id),
            "memories": data
        }

    if not isinstance(data, dict):
        return False

    memories = data.get("memories", [])

    if not isinstance(memories, list):
        return False

    memory_file = get_memory_file(chat_id)

    temp_file = memory_file.with_name(
        f"{memory_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )

    try:

        with MEMORY_LOCK:

            save_data = _normalize_data(chat_id, data)

            # Existing records are never truncated. Archival, when needed,
            # is done explicitly by add_memory and keeps the record.
            with open(
                temp_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    save_data,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            os.replace(
                temp_file,
                memory_file
            )

        return True

    except (OSError, TypeError, ValueError) as error:

        print(
            f"[-] Memory save error ({type(error).__name__})."
        )

        if temp_file.exists():

            try:
                temp_file.unlink()
            except OSError:
                pass

        return False


# -----------------------------------------
# ADD MEMORY
# -----------------------------------------

def _supersede(memories, old_item, new_id, now):

    old_item["status"] = "superseded"
    old_item["superseded_by"] = new_id
    old_item["superseded_at"] = now
    old_item["updated_at"] = now


def _choose_correction_target(candidates, content):
    """Choose one broad-category record to correct, never the whole category."""

    if not candidates:
        return None

    new_tokens = _tokenize(content)

    def rank(entry):

        index, item = entry

        overlap = len(
            new_tokens.intersection(_tokenize(item.get("content")))
        )

        return (
            overlap,
            str(item.get("updated_at", "")),
            str(item.get("created_at", "")),
            index
        )

    return max(enumerate(candidates), key=rank)[1]


def _archive_excess(memories):

    active = [
        item
        for item in memories
        if item.get("status") == "active"
    ]

    excess = len(active) - MAX_ACTIVE_MEMORIES

    if excess <= 0:
        return

    candidates = [
        item
        for item in active
        if item.get("category") not in ALWAYS_RELEVANT
    ]

    candidates.sort(
        key=lambda item: (
            _safe_float(item.get("importance", 0)),
            _safe_float(item.get("confidence", 0)),
            str(item.get("updated_at", ""))
        )
    )

    for item in candidates[:excess]:

        item["status"] = "archived"
        item["updated_at"] = _now_iso()


def add_memory(
    chat_id,
    category,
    content,
    source="explicit",
    importance=None,
    confidence=None,
    evidence=None,
    subject=None,
    correction=False,
    allow_sensitive=False,
    source_event=None,
    abort_check=None
):
    """Add one scored memory item without deleting existing history.

    source_event is a stable inbound identity (optionally with a candidate
    suffix). It makes a retried event's memory write a no-op once the same
    event-derived record has been durably saved.
    """

    if not isinstance(content, str):
        return False

    category = normalize_category(category)

    if category not in ALLOWED_CATEGORIES:
        return False

    content = re.sub(r"\s+", " ", content).strip()[:MAX_CONTENT_LENGTH]

    if not content:
        return False

    # Keep direct callers consistent with extracted memories: derive a
    # useful subject when one was not supplied.
    subject = _infer_subject(category, content, subject)

    if not allow_sensitive and contains_sensitive_data(content):
        print("[-] Memory skipped: sensitive information.")
        return False

    if (
        not allow_sensitive
        and isinstance(evidence, str)
        and contains_sensitive_data(evidence)
    ):
        print("[-] Memory skipped: sensitive information.")
        return False

    if not isinstance(source, str) or not source.strip():
        source = "explicit"

    with MEMORY_LOCK:

        if not _effect_allowed(abort_check):
            return False

        data = load_memory(chat_id)

        memories = data["memories"]

        if source_event:

            source_event = str(source_event)[:160]

            for item in memories:

                if item.get("source_event") == source_event:
                    return True

        normalized_content = content.casefold()

        # Exact duplicates are updated, not duplicated.
        for item in memories:

            if item.get("status") != "active":
                continue

            if (
                item.get("category") == category
                and str(item.get("content", "")).strip().casefold()
                == normalized_content
            ):

                item["confidence"] = max(
                    _safe_float(item.get("confidence", 0)),
                    _clamp(
                        confidence
                        if confidence is not None
                        else _default_confidence(source, category)
                    )
                )

                if (
                    "explicit" in source.casefold()
                    and "uncertain" in str(
                        item.get("source", "")
                    ).casefold()
                ):
                    item["source"] = source[:40]
                    item["evidence"] = (
                        evidence.strip()[:MAX_EVIDENCE_LENGTH]
                        if isinstance(evidence, str) and evidence.strip()
                        else content[:MAX_EVIDENCE_LENGTH]
                    )

                if importance is not None:
                    item["importance"] = max(
                        _safe_float(item.get("importance", 0)),
                        _clamp(importance)
                    )

                if isinstance(evidence, str) and evidence.strip():
                    item["evidence"] = evidence.strip()[:MAX_EVIDENCE_LENGTH]

                item["updated_at"] = _now_iso()

                if not _effect_allowed(abort_check):
                    return False

                if not save_memory(chat_id, data):
                    raise MemoryPersistenceError(
                        "Memory update could not be persisted."
                    )

                return True

        now = _now_iso()
        new_id = uuid.uuid4().hex[:12]

        targets = []
        fallback_targets = []

        for item in memories:

            if item.get("status") != "active":
                continue

            same_category = item.get("category") == category
            same_subject = (
                subject is not None
                and item.get("subject") == subject
            )

            if category == "preferred_name" and same_category:
                targets.append(item)
            elif source == "explicit_correction" or correction:
                if not same_category:
                    continue

                if same_subject and subject:

                    # Plans and events use broad subjects such as "plan".
                    # Correct only the best-matching record, not all of them.
                    if category in ("plan_goal", "important_event"):
                        fallback_targets.append(item)
                    else:
                        targets.append(item)

                elif category == "communication_preference":

                    # A legacy record without a subject may still be the
                    # intended target, but never supersede the whole category.
                    if subject is None and item.get("subject") is None:
                        fallback_targets.append(item)

                elif category in ("plan_goal", "important_event"):

                    old_subject = item.get("subject")

                    if (
                        subject in (None, "plan")
                        and old_subject in (None, "plan")
                    ):
                        fallback_targets.append(item)

                # Personal facts without a matching subject are left alone;
                # broad supersession would erase unrelated facts.
            elif subject in EXCLUSIVE_SUBJECTS and same_subject:
                targets.append(item)

        if not targets:

            fallback = _choose_correction_target(
                fallback_targets,
                content
            )

            if fallback is not None:
                targets.append(fallback)

        for item in targets:
            _supersede(memories, item, new_id, now)

        new_memory = {
            "id": new_id,
            "category": category,
            "content": content,
            "source": source[:40],
            "importance": _clamp(
                importance
                if importance is not None
                else calculate_importance(category, source, content)
            ),
            "confidence": _clamp(
                confidence
                if confidence is not None
                else _default_confidence(source, category)
            ),
            "evidence": (
                evidence.strip()[:MAX_EVIDENCE_LENGTH]
                if isinstance(evidence, str) and evidence.strip()
                else content[:MAX_EVIDENCE_LENGTH]
            ),
            "created_at": now,
            "updated_at": now,
            "last_relevant_at": None,
            "status": "active"
        }

        if subject:
            new_memory["subject"] = str(subject)[:80]

        if source_event:
            new_memory["source_event"] = source_event

        memories.append(new_memory)

        _archive_excess(memories)

        data["memories"] = memories

        if not _effect_allowed(abort_check):
            return False

        if not save_memory(chat_id, data):
            raise MemoryPersistenceError(
                "Memory could not be persisted."
            )

        return True


# -----------------------------------------
# MEMORY EXTRACTION
# -----------------------------------------

ENGLISH_REMEMBER = re.compile(
    r"^(?:please\s+)?(?:remember|note|don't forget)(?:\s+that)?\s*[:,\-]?\s*(.+)$",
    flags=re.IGNORECASE
)

PERSIAN_REMEMBER = re.compile(
    r"^(?:لطفا\s+)?(?:یادت باشه|یادت بمونه|این رو به خاطر بسپار|فراموش نکن)\s*[:،\-]?\s*(.+)$",
    flags=re.IGNORECASE
)

PREFERRED_NAME_PATTERNS = (
    r"^(?:از این به بعد\s+)?(?:منو|من را)\s+(.+?)\s+صدا(?:\s+کن|\s+بزن)$",
    r"^(?:از این به بعد\s+)?(?:منو|من را)\s+با\s+(.+?)\s+(?:صدا کن|خطاب کن)$",
    r"^(?:اسمم|اسم من|نام من)\s+(.+?)(?:\s+است|\s+هست|\s+ه)$",
    r"^(?:please\s+)?(?:call me|address me as)\s+(.+)$",
    r"^(?:my name is|i go by)\s+(.+)$"
)

NAME_NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|isn't|aren't|don't|do not|stop|no longer)\b|"
    r"(?:نیست|نباش|صدا نکن|خطاب نکن)",
    flags=re.IGNORECASE
)

MEMORY_REPORTED_SPEECH_PATTERN = re.compile(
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

CORRECTION_PATTERN = re.compile(
    r"(?:^|\b)(?:actually|in fact|correction|i switched|i changed|i moved|no longer|now i|these days|instead)(?:\b|$)|"
    r"(?:در واقع|در حقیقت|اشتباه گفتم|ببخشید|نه،|دیگه|اکنون|الان|به جای|تغییر کردم|سوئیچ کردم|مهاجرت کردم|به روز)",
    flags=re.IGNORECASE
)

CORRECTION_PREFIX = re.compile(
    r"^(?:actually|in fact|correction|در واقع|در حقیقت|اشتباه گفتم|ببخشید)"
    r"\s*(?:[:،,\-]\s*)?",
    flags=re.IGNORECASE
)


def _strip_correction_prefix(value):

    if not isinstance(value, str):
        return value

    return CORRECTION_PREFIX.sub("", value).strip()


def _is_uncertain(value):

    return bool(re.search(
        r"\b(?:maybe|perhaps|probably|might|i think|not sure|unsure)\b|"
        r"(?:شاید|احتمالا|احتمالاً|فکر کنم|مطمئن نیستم)",
        value,
        flags=re.IGNORECASE
    ))


def _clean_content(value):

    value = value.strip().strip('"').strip("'").strip()

    value = re.sub(r"[.!؟?]+$", "", value).strip()

    return value[:MAX_CONTENT_LENGTH]


def _is_transient_personal_fact(content):

    lowered = content.casefold()

    return bool(re.match(
        r"^i(?:'m| am)\s+(?:a\s+)?(?:bit|little|kind|sort|lot)\b",
        lowered
    ))


def _infer_subject(category, content, explicit_subject=None):

    if explicit_subject:
        return explicit_subject

    lowered = content.casefold()

    if category == "communication_preference":

        if any(word in lowered for word in (
            "english", "persian", "farsi", "فارسی", "انگلیسی",
            "language", "زبان"
        )):
            return "language"

        if any(word in lowered for word in (
            "emoji", "ایموجی", "شکلک"
        )):
            return "emoji_usage"

        if any(word in lowered for word in (
            "short", "brief", "long", "detailed", "مختصر", "کوتاه",
            "مفصل"
        )):
            return "message_length"

        if any(word in lowered for word in (
            "formal", "casual", "tone", "رسمی", "خودمونی", "لحن"
        )):
            return "tone"

        if any(word in lowered for word in (
            "repeat", "تکرار"
        )):
            return "conversation_style"

        if any(word in lowered for word in (
            "joke", "humor", "شوخی", "جوک"
        )):
            return "humor"

    if any(word in lowered for word in (
        "work with", "working with", "use ", "using ", "switched to",
        "django", "fastapi", "python", "programming", "framework",
        "با ", "کار می‌کنم", "استفاده می‌کنم", "سوئیچ", "مهاجرت"
    )):
        return "work_stack"

    if any(word in lowered for word in (
        "study", "studying", "رشته", "درس می‌خوانم", "تحصیل"
    )):
        return "studies"

    if any(word in lowered for word in (
        "work as", "work at", "work for", "my job", "my profession",
        "engineer", "developer", "شغلم", "کارم", "مهندس", "برنامه‌نویس"
    )):
        return "job_role"

    if any(word in lowered for word in (
        "i am from", "i'm from", "i am not from", "i'm not from",
        "not from", "اهل "
    )):
        return "origin"

    if any(word in lowered for word in (
        "live in", "moved to", "زندگی می‌کنم"
    )):
        return "location"

    if category == "personal_fact":

        if any(word in lowered for word in (
            "car", "bike", "motorcycle", "vehicle", "ماشین", "موتور"
        )):
            return "vehicle"

        if any(word in lowered for word in (
            "dog", "cat", "pet", "سگ", "گربه", "حیوان خانگی"
        )):
            return "pet"

        if any(word in lowered for word in (
            "house", "apartment", "home", "خانه", "آپارتمان"
        )):
            return "housing"

    if "birthday" in lowered or "تولد" in lowered:
        return "birthday"

    if any(word in lowered for word in (
        "coffee", "tea", "چای", "قهوه"
    )):
        return "beverage"

    if "favorite food" in lowered or "غذای مورد علاقه" in lowered:
        return "favorite_food"

    if "favorite music" in lowered or "موسیقی مورد علاقه" in lowered:
        return "favorite_music"

    if "favorite book" in lowered or "کتاب مورد علاقه" in lowered:
        return "favorite_book"

    if "favorite movie" in lowered or "فیلم مورد علاقه" in lowered:
        return "favorite_movie"

    if "learning" in lowered or "یاد می‌گیرم" in lowered:
        return "learning_topic"

    if "working on" in lowered or "project" in lowered or "پروژه" in lowered:
        return "project"

    return None


def _categorize_content(content):

    lowered = content.casefold()

    if any(word in lowered for word in (
        "emoji", "ایموجی", "شکلک", "formal", "رسمی", "casual",
        "خودمونی", "short answer", "کوتاه", "long answer", "مفصل",
        "short message", "long message", "short reply",
        "long reply", "voice message", "voice note", "text message",
        "english", "persian", "farsi", "فارسی", "انگلیسی",
        "tone", "لحن", "language", "زبان", "repeat", "تکرار", "joke", "شوخی"
    )):
        return "communication_preference"

    if any(word in lowered for word in (
        "birthday", "anniversary", "appointment", "meeting",
        "exam", "interview", "trip", "travel", "wedding", "party",
        "deadline", "تولد", "سالگرد", "قرار", "ملاقات", "event", "رویداد",
        "امتحان", "مصاحبه", "سفر", "عروسی", "جشن", "مهلت"
    )):
        return "important_event"

    if any(word in lowered for word in (
        "plan", "goal", "going to", "plan to", "want to learn",
        "want to start", "hope to", "move to", "will move",
        "will start", "start a", "برنامه", "هدف", "قرار است",
        "قصد دارم", "می‌خواهم"
    )):
        return "plan_goal"

    if any(word in lowered for word in (
        "like", "love", "enjoy", "interest", "hobby", "علاقه", "دوست دارم", "سرگرمی"
    )):
        return "interest"

    if any(word in lowered for word in (
        "prefer", "favorite", "hate", "dislike", "ترجیح", "مورد علاقه", "بهتره", "بدم می‌آید"
    )):
        return "preference"

    if any(word in lowered for word in (
        "work", "job", "live", "from", "my name", "i am", "i'm",
        "have a", "have an", "sister", "brother", "family",
        "کار", "شغل", "زندگی", "اسم", "هستم", "خواهر", "برادر", "خانواده"
    )):
        return "personal_fact"

    return "conversation_context"


def _preferred_name_candidate(message):

    for pattern in PREFERRED_NAME_PATTERNS:

        match = re.match(pattern, message, flags=re.IGNORECASE)

        if not match:
            continue

        content = _clean_content(match.group(1))

        if not content:
            continue

        if "?" in content or "؟" in content:
            continue

        if NAME_NEGATION_PATTERN.search(content):
            continue

        return content

    return None


def _fact_candidates(message):
    """Extract only clear first-person facts or explicit remember requests."""

    candidates = []

    remember_match = (
        ENGLISH_REMEMBER.match(message)
        or PERSIAN_REMEMBER.match(message)
    )

    if remember_match:

        content = _clean_content(remember_match.group(1))

        if (
            not content
            or len(content) < 3
            or "?" in content
            or "؟" in content
            or content.casefold() in {
                "this", "that", "it", "what i said",
                "این", "اون", "آن", "همین"
            }
        ):
            return []

        category = _categorize_content(content)

        candidates.append({
            "category": category,
            "content": content,
            "subject": _infer_subject(category, content),
            "confidence": 0.95,
            "source": (
                "explicit_correction"
                if CORRECTION_PATTERN.search(content)
                else "explicit"
            ),
            "correction": bool(CORRECTION_PATTERN.search(content))
        })

        return candidates

    lowered = message.casefold()

    # Questions are not facts.
    if "?" in message or "؟" in message:
        return []

    patterns = (
        (r"^i\s+(?:work|am working)\s+with\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+now\s+(?:work|am working)\s+with\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+now\s+(?:use|am using)\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i(?:'ve| have)\s+been\s+using\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+(?:use|am using|have been using)\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+(?:switched|changed|moved)\s+to\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+(?:switched|changed|moved)\s+from\s+.+?\s+to\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+no\s+longer\s+(?:use|work\s+with)\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i(?:'ve| have)\s+(?:switched|changed|moved)\s+to\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i(?:'ve| have)\s+(?:switched|changed|moved)\s+from\s+.+?\s+to\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+work\s+(?:as|at|for)\s+(.+)$", "personal_fact", "job_role"),
        (r"^i(?:'m| am)\s+(?:a|an)\s+(.+)$", "personal_fact", "job_role"),
        (r"^i\s+live\s+in\s+(.+)$", "personal_fact", "location"),
        (r"^i\s+(?:am|'m)\s+from\s+(.+)$", "personal_fact", "origin"),
        (r"^my\s+(?:job|profession)\s+is\s+(.+)$", "personal_fact", "job_role"),
        (r"^i\s+study\s+(.+)$", "personal_fact", "studies"),
        (r"^i\s+(?:am|'m)\s+studying\s+(.+)$", "personal_fact", "studies"),
        (r"^i\s+have\s+(?:a|an)\s+(exam|interview|appointment|meeting|wedding|party|trip)\b.*$", "important_event", None),
        (r"^i\s+have\s+(?:a|an)\s+(sister|brother|mother|father|wife|husband|son|daughter|child|dog|cat|pet|car|house|apartment)\b.*$", "personal_fact", None),
        (r"^i\s+(?:am|'m)\s+learning\s+(.+)$", "interest", "learning_topic"),
        (r"^i\s+(?:am|'m)\s+working\s+on\s+(.+)$", "plan_goal", "project"),
        (r"^i\s+(?:like|love|enjoy)\s+(.+)$", "interest", None),

        # Negative personal facts are facts, not preferences. They must be
        # handled before the broad negative-preference rule below.
        (r"^i\s+(?:don't|do\s+not|no\s+longer)\s+(?:have|own)\s+(.+)$", "personal_fact", None),
        (r"^i\s+(?:don't|do\s+not|no\s+longer)\s+live\s+in\s+(.+)$", "personal_fact", "location"),
        (r"^i\s+(?:am\s+not|'m\s+not)\s+from\s+(.+)$", "personal_fact", "origin"),
        (r"^i\s+(?:don't|do\s+not|no\s+longer)\s+work\s+(?:at|for|as)\s+(.+)$", "personal_fact", "job_role"),
        (r"^i\s+(?:don't|do\s+not|no\s+longer)\s+(?:use|work\s+with)\s+(.+)$", "personal_fact", "work_stack"),
        (r"^i\s+(?:don't|do\s+not|no\s+longer)\s+study\s+(.+)$", "personal_fact", "studies"),
        (r"^i\s+(?:am\s+not|'m\s+not)\s+(?:a|an)\s+(.+)$", "personal_fact", "job_role"),

        (r"^i\s+(?:don't|do\s+not)\s+(?:like|enjoy|prefer|want|need|care\s+about)\s+(.+)$", "preference", None),
        (r"^i\s+(?:hate|dislike)\s+(?:like\s+)?(.+)$", "preference", None),
        (r"^i\s+prefer\s+(.+)$", "preference", None),
        (r"^my\s+favorite\s+(.+?)\s+is\s+(.+)$", "preference", None),
        (r"^i\s+plan\s+to\s+(.+)$", "plan_goal", "plan"),
        (r"^i\s+(?:am|'m)\s+going\s+to\s+(.+)$", "plan_goal", "plan"),
        (r"^my\s+birthday\s+is\s+(.+)$", "important_event", "birthday")
    )

    for pattern, category, subject in patterns:

        if not re.match(pattern, message, flags=re.IGNORECASE):
            continue

        content = _clean_content(message)

        if category == "preference" and "favorite" in lowered:

            favorite_match = re.match(
                r"^my\s+favorite\s+(.+?)\s+is\s+(.+)$",
                message,
                flags=re.IGNORECASE
            )

            if favorite_match:
                subject = "favorite_" + re.sub(
                    r"\s+",
                    "_",
                    favorite_match.group(1).strip().casefold()
                )[:50]

        if (
            category == "personal_fact"
            and _is_transient_personal_fact(content)
        ):
            break

        candidates.append({
            "category": category,
            "content": content,
            "subject": _infer_subject(category, content, subject),
            "confidence": 0.82,
            "source": (
                "explicit_correction"
                if CORRECTION_PATTERN.search(message)
                else "explicit"
            ),
            "correction": bool(CORRECTION_PATTERN.search(message))
        })

        break

    if candidates:
        return candidates

    persian_patterns = (
        (r"^من\s+با\s+(.+?)\s+کار\s+می‌کنم$", "personal_fact", "work_stack"),
        (r"^من\s+از\s+(.+?)\s+استفاده\s+می‌کنم$", "personal_fact", "work_stack"),
        (r"^(?:به|روی)\s+(.+?)\s+(?:سوئیچ|مهاجرت|تغییر)\s+کردم$", "personal_fact", "work_stack"),
        (r"^من\s+(?:یک|یه)\s+(.+?)\s+هستم$", "personal_fact", "job_role"),
        (r"^(?:شغلم|کارم)\s+(.+?)\s+(?:است|هست|ه)$", "personal_fact", "job_role"),
        (r"^(?:من\s+)?در\s+(.+?)\s+زندگی\s+می‌کنم$", "personal_fact", "location"),
        (r"^من\s+(?:اهل|از)\s+(.+?)\s+هستم$", "personal_fact", "origin"),
        (r"^(?:من\s+)?(.+?)\s+یاد\s+می‌گیرم$", "interest", "learning_topic"),
        (r"^(?:برنامه\s+دارم|قرار\s+است|هدفم)\s+(.+)$", "plan_goal", "plan"),
        (r"^(?:دوست\s+دارم|ترجیح\s+می‌دم)\s+(.+)$", "preference", None),
        (r"^من\s+به\s+(.+?)\s+علاقه\s+دارم$", "interest", None),
        (r"^(?:تولدم|تاریخ\s+تولد|سالگرد)\s+(.+)$", "important_event", "birthday")
    )

    for pattern, category, subject in persian_patterns:

        if not re.match(pattern, message, flags=re.IGNORECASE):
            continue

        content = _clean_content(message)

        candidates.append({
            "category": category,
            "content": content,
            "subject": _infer_subject(category, content, subject),
            "confidence": 0.82,
            "source": (
                "explicit_correction"
                if CORRECTION_PATTERN.search(message)
                else "explicit"
            ),
            "correction": bool(CORRECTION_PATTERN.search(message))
        })

        break

    return candidates


def _event_source(event_key, category, content):
    """Build a stable per-candidate identity for a retried event."""

    if not event_key:
        return None

    digest = hashlib.sha256(
        f"{category}\0{str(content).casefold()}".encode("utf-8")
    ).hexdigest()[:20]

    return f"{str(event_key)[:120]}:{digest}"


def learn_explicit_memory(
    chat_id,
    message,
    event_key=None,
    abort_check=None
):

    if not _effect_allowed(abort_check):
        return False

    if not isinstance(message, str):
        return False

    message = re.sub(r"\s+", " ", message).strip()

    if not message or len(message) > 1000:
        return False

    if MEMORY_REPORTED_SPEECH_PATTERN.search(message):
        return False

    if message[0] in {'"', "'", "“", "‘", "«"}:
        return False

    if contains_sensitive_data(message):
        print("[-] Memory skipped: sensitive information.")
        return False

    is_correction = bool(CORRECTION_PATTERN.search(message))

    working_message = _strip_correction_prefix(message)

    preferred_name = _preferred_name_candidate(working_message)

    if preferred_name:

        return add_memory(
            chat_id=chat_id,
            category="preferred_name",
            content=preferred_name,
            source=(
                "explicit_correction"
                if CORRECTION_PATTERN.search(message)
                else "explicit"
            ),
            confidence=0.95,
            evidence=message,
            correction=bool(CORRECTION_PATTERN.search(message)),
            source_event=_event_source(
                event_key,
                "preferred_name",
                preferred_name
            ),
            abort_check=abort_check
        )

    candidates = _fact_candidates(working_message)

    if not candidates:
        return False

    saved = False
    seen = set()

    for candidate in candidates:

        if not _effect_allowed(abort_check):
            return False

        key = (
            candidate["category"],
            candidate["content"].casefold()
        )

        if key in seen:
            continue

        seen.add(key)

        # A tentative statement is kept for context, but it must not be
        # presented later as a confirmed fact.
        confidence = candidate["confidence"]

        source = candidate["source"]

        if _is_uncertain(candidate["content"]):
            confidence = min(confidence, 0.55)
            source = "uncertain"

        if is_correction and source == "explicit":
            source = "explicit_correction"

        result = add_memory(
            chat_id=chat_id,
            category=candidate["category"],
            content=candidate["content"],
            source=source,
            confidence=confidence,
            evidence=message,
            subject=candidate.get("subject"),
            correction=(
                candidate.get("correction", False)
                or is_correction
            ),
            source_event=_event_source(
                event_key,
                candidate["category"],
                candidate["content"]
            ),
            abort_check=abort_check
        )

        saved = result or saved

    if saved:
        print(f"[+] Memory saved for chat {chat_id}")

    return saved


# -----------------------------------------
# REMOVE / CLEAR / MIGRATE
# -----------------------------------------

def remove_memory(chat_id, item_id):

    with MEMORY_LOCK:

        data = load_memory(chat_id)

        old_memories = data["memories"]

        new_memories = [
            item
            for item in old_memories
            if item.get("id") != item_id
        ]

        if len(new_memories) == len(old_memories):
            return False

        data["memories"] = new_memories

        return save_memory(chat_id, data)


def clear_memory(chat_id):

    return save_memory(
        chat_id,
        {
            "version": MEMORY_VERSION,
            "chat_id": str(chat_id),
            "memories": []
        }
    )


def migrate_memory(chat_id):
    """Rewrite the current file in v2 form without losing records."""

    with MEMORY_LOCK:
        return save_memory(chat_id, load_memory(chat_id))


# -----------------------------------------
# RETRIEVAL
# -----------------------------------------

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "is", "are", "was", "were", "my", "me", "i", "you", "your", "about",
    "what", "which", "who", "how", "do", "did", "does", "have", "has",
    "please", "tell", "remember", "previous", "current", "the", "that",
    "this", "it", "be", "am", "as", "at", "from", "we", "our", "us",
    "من", "تو", "او", "ما", "شما", "آن", "این", "که", "را", "به", "با",
    "در", "از", "برای", "است", "هست", "بود", "چه", "چی", "چطور", "یادت",
    "بگو", "درباره", "قبلی", "الان", "هم", "و", "یا"
}

SYNONYMS = {
    "django": {"programming", "work_stack", "framework"},
    "fastapi": {"programming", "work_stack", "framework"},
    "python": {"programming", "work_stack", "language"},
    "javascript": {"programming", "work_stack", "language"},
    "react": {"programming", "work_stack", "framework"},
    "programming": {"programming", "work_stack", "technology"},
    "code": {"programming", "work_stack", "technology"},
    "coding": {"programming", "work_stack", "technology"},
    "developer": {"programming", "work_stack", "job_role"},
    "project": {"project", "work_stack", "plan"},
    "job": {"job_role", "work"},
    "work": {"job_role", "work_stack"},
    "career": {"job_role", "work"},
    "hobby": {"interest", "activity"},
    "hobbies": {"interest", "activity"},
    "interest": {"interest", "hobby", "activity"},
    "interests": {"interest", "hobby", "activity"},
    "where": {"location", "origin"},
    "living": {"job_role", "work"},
    "occupation": {"job_role", "work"},
    "profession": {"job_role", "work"},
    "sibling": {"sister", "brother", "family"},
    "siblings": {"sister", "brother", "family"},
    "family": {"family", "sister", "brother"},
    "dislike": {"preference", "hate"},
    "dislikes": {"preference", "hate"},
    "hate": {"preference", "dislike"},
    "like": {"interest", "preference"},
    "love": {"interest", "preference"},
    "food": {"food", "preference"},
    "music": {"music", "interest"},
    "book": {"book", "interest"},
    "movie": {"movie", "interest"},
    "goal": {"plan_goal", "plan"},
    "goals": {"plan_goal", "plan"},
    "plan": {"plan_goal"},
    "plans": {"plan_goal", "plan"},
    "future": {"plan_goal", "plan"},
    "event": {"important_event", "event"},
    "events": {"important_event", "event"},
    "exam": {"important_event", "event"},
    "exams": {"important_event", "event"},
    "interview": {"important_event", "event"},
    "برنامه": {"programming", "plan_goal"},
    "پروژه": {"project", "work_stack"},
    "شغل": {"job_role", "work"},
    "کار": {"job_role", "work"},
    "غذا": {"food", "preference"},
    "موسیقی": {"music", "interest"},
    "کتاب": {"book", "interest"},
    "فیلم": {"movie", "interest"}
}

CATEGORY_KEYWORDS = {
    "personal_fact": {
        "work", "job", "programming", "project", "location", "origin",
        "live", "where", "family", "sister", "brother"
    },
    "interest": {"interest", "hobby", "like", "love", "activity"},
    "preference": {"prefer", "favorite", "food", "music", "book", "movie", "dislike", "hate"},
    "plan_goal": {"plan", "goal", "future", "project"},
    "important_event": {
        "event", "birthday", "anniversary", "exam", "interview", "trip",
        "travel", "wedding"
    },
    "communication_preference": {"emoji", "formal", "casual", "short", "long", "tone"},
    "conversation_context": {"context", "conversation"},
    "preferred_name": {"name", "call"},
    "correction": {"correction", "changed"}
}


def _tokenize(value):

    if not isinstance(value, str):
        return set()

    text = value.casefold().replace("\u200c", " ")

    raw_tokens = re.findall(
        r"[a-z0-9_+#.]+|[\u0600-\u06ff]+",
        text
    )

    tokens = set()

    for token in raw_tokens:

        token = token.strip(".")

        if len(token) < 2 or token in STOPWORDS:
            continue

        tokens.add(token)

        tokens.update(SYNONYMS.get(token, set()))

        # A deliberately small, dependency-free plural normalization so
        # questions such as "what are my plans?" match "plan".
        if token.endswith("s") and len(token) > 3:
            singular = token[:-1]
            tokens.add(singular)
            tokens.update(SYNONYMS.get(singular, set()))

    return tokens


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


def _recency_score(item):

    updated = _parse_datetime(item.get("updated_at"))

    if updated is None:
        return 0.0

    age_days = max(0.0, (datetime.now() - updated).total_seconds() / 86400)

    return max(0.0, 1.0 - min(age_days, 180.0) / 180.0)


def memory_relevance_score(item, query_tokens):

    if not isinstance(item, dict):
        return 0.0

    if isinstance(query_tokens, str):
        query_tokens = _tokenize(query_tokens)

    if not isinstance(query_tokens, (set, frozenset)):
        query_tokens = set()

    if item.get("status") != "active":
        return 0.0

    content = item.get("content")

    if contains_sensitive_data(content):
        return 0.0

    content_tokens = _tokenize(content)

    overlap = query_tokens.intersection(content_tokens)

    category = item.get("category", "conversation_context")

    subject_hit = bool(
        query_tokens.intersection(
            _tokenize(item.get("subject"))
        )
    )

    category_hit = bool(
        query_tokens.intersection(CATEGORY_KEYWORDS.get(category, set()))
    )

    # Category keywords are only a small ranking boost. They must never be
    # sufficient on their own for ordinary memories: otherwise a broad word
    # such as "food" pulls unrelated preferences into the prompt.
    if (
        not overlap
        and not subject_hit
        and category not in ALWAYS_RELEVANT
    ):
        return 0.0

    score = len(overlap) * 3.0
    score += 3.0 if subject_hit else 0.0
    score += 1.5 if category_hit else 0.0
    score += _safe_float(item.get("importance", 0.4)) * 2.0
    score += _safe_float(item.get("confidence", 0.5))
    score += _recency_score(item) * 0.5

    if category in ALWAYS_RELEVANT:
        score += 2.0

    return score


def retrieve_relevant_memories(
    chat_id,
    query=None,
    limit=8
):

    data = load_memory(chat_id)
    memories = data["memories"]

    active = [
        item
        for item in memories
        if item.get("status") == "active"
        and not contains_sensitive_data(item.get("content"))
    ]

    if not active:
        return []

    if not isinstance(query, str) or not query.strip():

        active.sort(
            key=lambda item: (
                _safe_float(item.get("importance", 0)),
                _safe_float(item.get("confidence", 0)),
                str(item.get("updated_at", ""))
            ),
            reverse=True
        )

        return active[:max(1, int(limit))]

    query_tokens = _tokenize(query)

    scored = []

    for item in active:

        score = memory_relevance_score(item, query_tokens)

        if score > 0:
            scored.append((score, item))

    scored.sort(
        key=lambda pair: (
            pair[0],
            _safe_float(pair[1].get("importance", 0)),
            str(pair[1].get("updated_at", ""))
        ),
        reverse=True
    )

    return [
        item
        for _, item in scored[:max(1, int(limit))]
    ]


def mark_memories_relevant(chat_id, item_ids):

    if not item_ids:
        return False

    wanted = {str(item_id) for item_id in item_ids}

    with MEMORY_LOCK:

        data = load_memory(chat_id)

        changed = False
        now = _now_iso()

        for item in data["memories"]:

            if str(item.get("id")) in wanted and item.get("status") == "active":

                item["last_relevant_at"] = now
                changed = True

        if not changed:
            return False

        return save_memory(chat_id, data)


# -----------------------------------------
# FORMAT MEMORY FOR AI
# -----------------------------------------

def format_memory_context(
    chat_id,
    max_chars=1800,
    query=None
):
    """Return only active, query-relevant memories for the AI prompt."""

    if isinstance(max_chars, str) and query is None:
        query = max_chars
        max_chars = 1800

    try:
        max_chars = int(max_chars)
    except (TypeError, ValueError):
        max_chars = 1800

    if max_chars <= 0:
        return ""

    memories = retrieve_relevant_memories(
        chat_id,
        query=query,
        limit=8
    )

    if not memories:
        return ""

    lines = []
    selected_ids = []

    for item in memories:

        category = item.get("category", "conversation_context")

        label = CATEGORY_LABELS.get(category, "اطلاعات")

        confidence = _safe_float(item.get("confidence", 0.5))

        if confidence < 0.7:
            label += " (نامطمئن)"

        content = str(item.get("content", "")).strip()

        if not content:
            continue

        line = f"- {label}: {content}"

        # Keep whole lines whenever possible.
        if lines and len("\n".join(lines + [line])) > max_chars:
            break

        if not lines and len(line) > max_chars:
            line = line[:max_chars]

        lines.append(line)
        selected_ids.append(item.get("id"))

    if not lines:
        return ""

    try:
        mark_memories_relevant(
            chat_id,
            selected_ids
        )
    except Exception:
        pass

    return "\n".join(lines)
