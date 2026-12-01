import asyncio

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from telethon import events

import inbound_manager

from config import (
    AUTO_REPLY,
    validate_config
)

from instance_lock import (
    SingleInstanceError,
    SingleInstanceLock
)

from telegram_client import connect_telegram

from ai_engine import generate_reply

from reply_manager import (
    add_suggestion,
    update_status,
    claim_new_messages,
    refresh_claim,
    recover_orphaned_claims,
    complete_claim,
    release_claim,
    is_message_processed,
    are_messages_processed,
    load_replies,
    QueueIdentityError,
    delivery_report
)

from memory import (
    get_memory_file,
    load_memory,
    save_memory,
    learn_explicit_memory,
    format_memory_context
)

from learning_engine import (
    learn_from_message,
    load_learned_preferences
)

from user_profiles import (
    record_incoming_message,
    profile_analysis_is_due,
    analyze_user_profile,
    load_user_profile
)


# -----------------------------------------
# SETTINGS
# -----------------------------------------

MAX_HISTORY = 10

# One OS lock per bot data directory. Overridable in tests; never PID-only.
INSTANCE_LOCK_PATH = Path(__file__).resolve().parent / "data" / ".bot.lock"

# زمان انتظار بعد از آخرین پیام مخاطب
MESSAGE_BATCH_DELAY = 1.2


# -----------------------------------------
# CHAT QUEUE
# -----------------------------------------

# صف پیام‌های هر مخاطب
pending_messages = {}

# worker مستقل برای هر مخاطب
chat_workers = {}

# زمان آخرین پیام هر مخاطب
last_message_times = {}

# How often unfinished durable inbound work is returned to the workers.
INBOUND_RECOVERY_INTERVAL = 5


# -----------------------------------------
# DURABLE INBOUND HELPERS
# -----------------------------------------

class StartupStorageError(RuntimeError):
    """Fatal startup storage/recovery failure that must exit nonzero."""


def _abort_startup(label, error):
    print(
        f"[-] Fatal {label} storage error "
        f"({type(error).__name__}); startup aborted."
    )

    raise StartupStorageError(
        f"{label} startup storage failure"
    ) from error


def _report_queue_identity_status(status):
    """Report aggregate queue identity counts without record content.

    The status comes from reply_manager.load_replies(with_status=True), which
    is the same validation path used by every queue operation. This function
    never writes, repairs, or classifies individual records itself.
    """

    entries = int(status.get("entries", 0) or 0)
    invalid_entries = int(status.get("invalid_entries", 0) or 0)
    canonical = int(status.get("canonical_entries", 0) or 0)
    ambiguous = int(status.get("ambiguous_entries", 0) or 0)
    unusable = int(status.get("unusable_entries", 0) or 0)
    identity_review = int(
        status.get(
            "identity_review_entries",
            ambiguous + unusable
        )
        or 0
    )
    review_required = (
        status.get("status") == "review_required"
        or identity_review > 0
    )

    print(
        f"[+] Reply queue loaded: "
        f"{entries + invalid_entries} total entries "
        f"({entries} valid, {invalid_entries} invalid)."
    )

    print(
        f"[+] Queue identities: canonical={canonical}, "
        f"ambiguous={ambiguous}, unusable={unusable}."
    )

    print(
        f"[+] Queue records requiring manual identity review: "
        f"{identity_review}."
    )

    if invalid_entries:

        print(
            f"[!] {invalid_entries} invalid queue record(s) were skipped "
            f"and preserved for manual review."
        )

    if review_required:

        print(
            "[!] Legacy queue identities require manual review; automatic "
            "processing remains blocked for affected records. No automatic "
            "repair, migration, deletion, or rewrite was performed."
        )


class RecoveredEvent:
    """Serializable journal record exposed through the existing event API."""

    def __init__(self, record):

        self.chat_id = record["chat_id"]
        self.id = record["message_id"]
        self.raw_text = record.get("text", "")
        self.is_private = True
        self.sender_id = (
            record.get("sender", {}) or {}
        ).get("sender_id")

        try:
            self.date = datetime.fromisoformat(
                record.get("message_date")
            )
        except (TypeError, ValueError):
            self.date = None

        self._sender_snapshot = record.get("sender") or {}
        self._inbound_sequence = record.get("sequence")

    async def get_sender(self):

        return SimpleNamespace(
            first_name=self._sender_snapshot.get(
                "display_name",
                "Unknown"
            ),
            username=self._sender_snapshot.get("username")
        )

    async def get_input_chat(self):

        return self.chat_id


async def _event_sender_snapshot(event):
    """Capture only serializable sender fields for restart recovery."""

    sender = getattr(event, "sender", None)

    if sender is None:

        try:
            sender = await event.get_sender()
        except Exception:
            sender = None

    if sender is None:

        return {
            "display_name": "Unknown",
            "username": None,
            "sender_id": getattr(event, "sender_id", None)
        }

    display_name = (
        getattr(sender, "first_name", None)
        or getattr(sender, "title", None)
        or "Unknown"
    )

    return {
        "display_name": display_name,
        "username": getattr(sender, "username", None),
        "sender_id": (
            getattr(sender, "id", None)
            or getattr(event, "sender_id", None)
        )
    }


def _pending_contains(chat_id, message_id):

    for event in pending_messages.get(chat_id, []):

        if str(event.id) == str(message_id):
            return True

    return False


def _event_sequence(event):
    sequence = getattr(event, "_inbound_sequence", None)

    if sequence is not None:

        try:
            return int(sequence)
        except (TypeError, ValueError):
            pass

    try:
        return int(getattr(event, "id", 0))
    except (TypeError, ValueError):
        return 0


def _schedule_recovered_record(record, client):
    """Put one unfinished record back into the in-memory chat batch.

    Recovered records are merged by their durable journal sequence, not
    appended behind newer pending work. This preserves per-chat ordering.
    """

    chat_id = record["chat_id"]
    message_id = record["message_id"]

    if _pending_contains(chat_id, message_id):
        return False

    # A live per-chat worker may have already popped this batch; it will
    # complete or fail the record. Do not add a second in-memory copy while
    # that worker is still running.
    existing_worker = chat_workers.get(chat_id)

    if existing_worker is not None and not existing_worker.done():
        return False

    event = RecoveredEvent(record)
    queue = pending_messages.setdefault(chat_id, [])
    sequence = _event_sequence(event)
    insert_at = len(queue)

    for index, queued_event in enumerate(queue):

        if sequence < _event_sequence(queued_event):
            insert_at = index
            break

    queue.insert(insert_at, event)

    last_message_times[chat_id] = (
        asyncio.get_running_loop().time()
    )

    worker = chat_workers.get(chat_id)

    if worker is None or worker.done():

        chat_workers[chat_id] = asyncio.create_task(
            chat_worker(
                client,
                chat_id
            )
        )

    return True


async def _recover_inbound_work(client):
    """Return ready journal records to their per-chat workers.

    Idempotent: records already present in pending_messages are not added
    twice, and workers re-check durable state before processing.
    """

    recovered = await asyncio.to_thread(
        inbound_manager.recover_startup
    )

    if recovered:

        print(
            f"[+] Recovered {recovered} interrupted inbound "
            f"record(s)."
        )

    # Expired leases from this process run are also recoverable.
    await asyncio.to_thread(
        inbound_manager.recover_expired_leases
    )

    records = await asyncio.to_thread(
        inbound_manager.ready_records
    )

    scheduled = 0

    for record in records:

        if _schedule_recovered_record(record, client):
            scheduled += 1

    if scheduled:

        print(
            f"[+] Re-queued {scheduled} durable inbound "
            f"record(s) for processing."
        )

    counts = await asyncio.to_thread(
        inbound_manager.state_counts
    )

    dead_count = counts.get("dead_letter", 0)

    if dead_count:

        summary = await asyncio.to_thread(
            inbound_manager.dead_letter_summary
        )

        print(
            f"[!] Inbound dead-letter count: {dead_count}. "
            f"IDs: {', '.join(str(item['record_id']) for item in summary['records'])}"
        )

    review_count = counts.get("identity_review", 0)

    if review_count:

        print(
            f"[!] Inbound identity-review count: {review_count}. "
            f"Automatic processing is blocked for these records."
        )

    delivery = await asyncio.to_thread(
        delivery_report
    )

    if (
        delivery["stranded_pending"]
        or delivery["uncertain_sending"]
        or delivery["send_failed"]
    ):

        print(
            f"[!] AUTO_REPLY delivery review: "
            f"pending/unsent={delivery['stranded_pending']}, "
            f"uncertain={delivery['uncertain_sending']}, "
            f"send_failed={delivery['send_failed']}. "
            f"Automatic resend is disabled."
        )


async def _inbound_recovery_loop(client):

    while True:

        try:

            await _recover_inbound_work(client)

        except asyncio.CancelledError:

            raise

        except Exception as error:

            # A storage error must not be converted into an empty journal.
            # Keep the task alive so an operator can repair the file.
            print(
                f"[-] Inbound recovery error "
                f"({type(error).__name__})."
            )

        await asyncio.sleep(
            INBOUND_RECOVERY_INTERVAL
        )


# -----------------------------------------
# GET CHAT HISTORY
# -----------------------------------------

async def get_chat_history(
    client,
    event,
    excluded_message_ids=None
):

    history = []

    if excluded_message_ids is None:

        excluded_message_ids = set()

    else:

        excluded_message_ids = set(
            excluded_message_ids
        )

    try:

        me = await client.get_me()

        messages = await client.get_messages(
            event.chat_id,
            limit=MAX_HISTORY + len(excluded_message_ids)
        )

        messages = [
            message
            for message in messages
            if (
                message.id not in excluded_message_ids
                and message.message
                and message.message.strip()
            )
        ]

        messages.reverse()

        messages = messages[-MAX_HISTORY:]

        for message in messages:

            sender = (
                "me"
                if message.sender_id == me.id
                else "partner"
            )

            history.append({
                "sender": sender,
                "text": message.message,
                "message_id": message.id
            })

        return history

    except Exception as error:

        print(
            f"[-] History loading error ({type(error).__name__})."
        )

        return []


# -----------------------------------------
# PROCESS MESSAGE BATCH
# -----------------------------------------

REQUIRED_INBOUND_EFFECTS = (
    "profile_record",
    "explicit_memory",
    "behavior_learning"
)


def _raise_if_lease_lost(lease_state):
    if lease_state and lease_state.get("lost"):
        raise inbound_manager.InboundLeaseError(
            "Processing lease was lost before completion."
        )


def _processing_effect_allowed(lease_state):
    """Side effects are allowed only while this worker still owns the batch."""

    if not lease_state:
        return True

    return not (
        lease_state.get("lost")
        or lease_state.get("cancelled")
    )


def _raise_if_processing_aborted(lease_state):
    if lease_state and lease_state.get("cancelled"):
        raise asyncio.CancelledError()

    _raise_if_lease_lost(lease_state)


def _effect_completed(effects_by_record, record_id, effect_name):
    if not record_id:
        return False

    return effect_name in (
        (effects_by_record or {}).get(record_id) or {}
    )


def _all_effects_completed(effects_by_record, record_ids, effect_name):
    if not record_ids:
        return False

    return all(
        _effect_completed(effects_by_record, record_id, effect_name)
        for record_id in record_ids
    )


async def _mark_inbound_effects(
    record_ids,
    inbound_token,
    effect_name,
    effects_by_record
):
    """Persist completed effects after their side effect was committed.

    Residual cancellation window: the worker can commit a durable side effect
    and then be cancelled or lose its lease before this ledger update runs.
    Required profile/memory/behavior effects carry durable event keys, so the
    retry path reconciles them without applying the effect twice. This is not
    exactly-once for arbitrary future effects; keep new effects idempotent.
    """

    record_ids = [
        record_id
        for record_id in (record_ids or [])
        if record_id
    ]

    if not record_ids or not inbound_token:
        return

    await asyncio.to_thread(
        inbound_manager.mark_effects_completed,
        record_ids,
        inbound_token,
        [effect_name]
    )

    for record_id in record_ids:
        effects_by_record.setdefault(record_id, {})[effect_name] = True


async def _refresh_processing_leases(
    claim_token,
    inbound_record_ids,
    inbound_token
):
    if claim_token:

        refreshed = await asyncio.to_thread(
            refresh_claim,
            claim_token
        )

        if not refreshed:
            raise inbound_manager.InboundLeaseError(
                "Reply-claim lease was lost."
            )

    if inbound_record_ids and inbound_token:

        refreshed = await asyncio.to_thread(
            inbound_manager.refresh_leases,
            inbound_record_ids,
            inbound_token
        )

        if not refreshed:
            raise inbound_manager.InboundLeaseError(
                "Inbound lease was lost."
            )


async def _lease_heartbeat(
    claim_token,
    inbound_record_ids,
    inbound_token,
    interval,
    lease_state
):
    """Renew both leases until the worker cancels this task."""

    try:

        while True:

            await asyncio.sleep(interval)

            try:

                if claim_token:

                    if not await asyncio.to_thread(
                        refresh_claim,
                        claim_token
                    ):
                        lease_state["lost"] = True
                        lease_state["error"] = "reply_claim_lost"
                        print(
                            "[!] Reply-claim lease renewal failed; "
                            "this worker will not complete or fail the batch."
                        )
                        return

                if inbound_record_ids and inbound_token:

                    if not await asyncio.to_thread(
                        inbound_manager.refresh_leases,
                        inbound_record_ids,
                        inbound_token
                    ):
                        lease_state["lost"] = True
                        lease_state["error"] = "inbound_lease_lost"
                        print(
                            "[!] Inbound lease renewal failed; "
                            "this worker will not complete or fail the batch."
                        )
                        return

            except asyncio.CancelledError:
                raise
            except Exception as error:
                lease_state["lost"] = True
                lease_state["error"] = type(error).__name__
                print(
                    f"[!] Lease heartbeat error "
                    f"({type(error).__name__}); old worker will not "
                    f"complete or fail the batch."
                )
                return

    except asyncio.CancelledError:
        raise


async def _quarantine_identity_review(
    chat_id,
    message_ids,
    lease_token=None,
    reason="queue_identity_ambiguous"
):
    record_ids = [
        inbound_manager.make_record_id(chat_id, current_id)
        for current_id in message_ids
    ]

    try:

        changed = await asyncio.to_thread(
            inbound_manager.mark_identity_review,
            record_ids,
            lease_token,
            reason
        )

        if changed:
            print(
                f"[!] Inbound identity review set for {changed} "
                f"record(s) in chat {chat_id}; automatic processing blocked."
            )

    except Exception as error:

        print(
            f"[-] Inbound identity-review update error "
            f"({type(error).__name__})."
        )


async def _complete_already_queued_inbound(chat_id, events):
    """Complete pending journal rows that exactly match the durable queue.

    The journal row is claimed first so completion always carries a live
    token. A blocked/processing/completed row is left alone.
    """

    for event in events:

        try:

            already_queued = await asyncio.to_thread(
                is_message_processed,
                chat_id,
                [event.id]
            )

            if not already_queued:
                continue

            inbound_claim = await asyncio.to_thread(
                inbound_manager.claim_for_messages,
                chat_id,
                [event.id]
            )

            token = inbound_claim.get("token")
            records = inbound_claim.get("claimed", [])

            if token and records:

                record_ids = [
                    record["record_id"]
                    for record in records
                ]

                missing_effects = await asyncio.to_thread(
                    inbound_manager.missing_required_effects,
                    record_ids,
                    REQUIRED_INBOUND_EFFECTS
                )

                if missing_effects:

                    await asyncio.to_thread(
                        inbound_manager.mark_failed,
                        record_ids,
                        token,
                        "incomplete_effects"
                    )

                    print(
                        f"[-] Queued inbound record has incomplete "
                        f"required effects; completion refused."
                    )

                    continue

                await asyncio.to_thread(
                    inbound_manager.mark_completed,
                    record_ids,
                    token
                )

        except QueueIdentityError as error:

            await _quarantine_identity_review(
                chat_id,
                [event.id],
                reason="queue_identity_ambiguous"
            )

            print(
                f"[!] Queue identity review required for chat {chat_id}; "
                f"legacy entries: {', '.join(error.legacy_entry_ids)}."
            )

        except Exception as error:

            print(
                f"[-] Inbound completion check error "
                f"({type(error).__name__})."
            )


async def process_message_batch(
    client,
    events_batch
):
    """Claim a batch before learning and AI work, then process it once."""

    if not events_batch:
        return

    valid_events = []

    # -------------------------------------
    # VALIDATE EVENTS
    # -------------------------------------

    for event in events_batch:

        if not event.is_private:
            continue

        message = (
            event.raw_text or ""
        ).strip()

        if message:
            valid_events.append(event)

    if not valid_events:

        print(
            "[-] Empty batch. Ignored."
        )

        return

    chat_id = valid_events[0].chat_id

    message_ids = [
        event.id
        for event in valid_events
    ]

    # Reserve the batch before profile updates, memory changes, behavioral
    # learning, and the Groq request. Only IDs that are still free are
    # reserved, so an overlapping redelivery cannot hide a new message.
    try:

        claim = await asyncio.to_thread(
            claim_new_messages,
            chat_id,
            message_ids
        )

    except QueueIdentityError as error:

        await _quarantine_identity_review(
            chat_id,
            message_ids,
            reason="queue_identity_ambiguous"
        )

        print(
            f"[!] Queue identity review required for chat {chat_id}; "
            f"automatic processing blocked. Legacy entries: "
            f"{', '.join(error.legacy_entry_ids)}."
        )

        return

    if claim is None:

        # If the queue already owns these IDs, claim and complete their
        # durable inbound rows under a live token. If another worker owns an
        # active claim, leave the records pending for recovery instead of
        # falsely completing them.
        await _complete_already_queued_inbound(
            chat_id,
            valid_events
        )

        print(
            f"[-] Duplicate message batch skipped for chat {chat_id}."
        )

        return

    claim_token = claim["token"]
    claimed_ids = claim["message_ids"]

    if claimed_ids:

        claimed_id_set = {
            str(current_id)
            for current_id in claimed_ids
        }

        filtered_events = []
        filtered_ids = set()

        for event in valid_events:

            event_key = str(event.id)

            if event_key not in claimed_id_set:
                continue

            # Guard against the same event being queued twice in one batch.
            if event_key in filtered_ids:
                continue

            filtered_ids.add(event_key)
            filtered_events.append(event)

        valid_events = filtered_events

        if not valid_events:

            await asyncio.to_thread(
                release_claim,
                claim_token
            )

            return

        # Duplicate IDs were removed; only the newly reserved IDs are used
        # for history exclusion and the final queue check.
        message_ids = claimed_ids

    # Claim the durable inbound records before any profile, memory, or AI
    # side effect. Processing is allowed without journal records for direct
    # callers/tests, but a batch with a mixture of journaled and unjournaled
    # events is rejected rather than silently bypassing durability.
    try:

        inbound_claim = await asyncio.to_thread(
            inbound_manager.claim_for_messages,
            chat_id,
            message_ids
        )

    except BaseException:

        try:
            release_claim(claim_token)
        except Exception:
            pass

        raise

    inbound_records = inbound_claim["claimed"]
    inbound_record_ids = [
        record["record_id"]
        for record in inbound_records
    ]
    inbound_token = inbound_claim.get("token")

    known_ids = inbound_claim["known_ids"]
    blocked_ids = inbound_claim["blocked_ids"]
    untracked_ids = inbound_claim["untracked_ids"]

    if known_ids and (
        blocked_ids
        or untracked_ids
        or len(inbound_records) != len(message_ids)
    ):

        # Never process only part of a journaled batch. Return the durable
        # records to retry_wait and release the reply claim for a later run.
        if inbound_record_ids:

            try:
                await asyncio.to_thread(
                    inbound_manager.release_records,
                    inbound_record_ids,
                    inbound_token,
                    "batch_claim_incomplete"
                )
            except Exception as error:
                print(
                    f"[-] Inbound release error "
                    f"({type(error).__name__})."
                )

        await asyncio.to_thread(
            release_claim,
            claim_token
        )

        print(
            f"[-] Inbound batch claim incomplete for chat {chat_id}; "
            f"retry deferred."
        )

        return

    lease_state = {
        "lost": False,
        "cancelled": False,
        "error": None
    }
    heartbeat_task = asyncio.create_task(
        _lease_heartbeat(
            claim_token,
            inbound_record_ids,
            inbound_token,
            inbound_manager.lease_refresh_interval(),
            lease_state
        )
    )
    handled = False

    try:

        try:

            await _process_validated_batch(
                client,
                valid_events,
                claim_token,
                inbound_record_ids=inbound_record_ids,
                inbound_token=inbound_token,
                inbound_records=inbound_records,
                lease_state=lease_state
            )

        finally:

            heartbeat_task.cancel()

            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        _raise_if_lease_lost(lease_state)

        handled = await asyncio.to_thread(
            are_messages_processed,
            chat_id,
            message_ids
        )

    except QueueIdentityError as error:

        try:
            await asyncio.to_thread(
                release_claim,
                claim_token
            )
        except Exception:
            pass

        if inbound_record_ids:
            await _quarantine_identity_review(
                chat_id,
                message_ids,
                inbound_token,
                "queue_identity_ambiguous"
            )

        print(
            f"[!] Queue identity review required for chat {chat_id}; "
            f"automatic processing blocked. Legacy entries: "
            f"{', '.join(error.legacy_entry_ids)}."
        )

        return

    except Exception as error:

        # Failed processing must not permanently block a legitimate retry.
        # The inbound record moves to bounded retry/dead-letter state; it is
        # never marked completed merely because an AI request was attempted.
        try:
            await asyncio.to_thread(
                release_claim,
                claim_token
            )
        except Exception as release_error:
            print(
                f"[-] Claim release error "
                f"({type(release_error).__name__})."
            )

        if inbound_record_ids and not lease_state.get("lost"):

            try:
                await asyncio.to_thread(
                    inbound_manager.mark_failed,
                    inbound_record_ids,
                    inbound_token,
                    type(error).__name__
                )
            except Exception as inbound_error:
                print(
                    f"[-] Inbound failure record error "
                    f"({type(inbound_error).__name__})."
                )

        elif inbound_record_ids:
            print(
                "[-] Inbound lease was lost; leaving records for recovery."
            )

        raise

    except BaseException as error:

        # Mark cancellation before cleanup. A to_thread call that outlives
        # this coroutine observes the flag and refuses new persistence.
        lease_state["cancelled"] = True

        # Cancellation (for example, shutdown) is not an Exception, but the
        # lease must still be released. Use synchronous helpers here so
        # cleanup is not itself cancelled by the pending cancellation.
        try:
            release_claim(claim_token)
        except Exception:
            pass

        if inbound_record_ids and not lease_state.get("lost"):

            try:
                inbound_manager.mark_failed(
                    inbound_record_ids,
                    inbound_token,
                    type(error).__name__
                )
            except Exception as inbound_error:
                print(
                    f"[-] Inbound cancellation record error "
                    f"({type(inbound_error).__name__})."
                )

        elif inbound_record_ids:
            print(
                "[-] Inbound lease was lost; leaving records for recovery."
            )

        raise

    if lease_state.get("lost"):

        # A worker whose renewal failed is not allowed to complete or fail
        # the record with its old token. Recovery will reclaim it after lease
        # expiry; the durable queue protects any suggestion already written.
        try:
            await asyncio.to_thread(
                release_claim,
                claim_token
            )
        except Exception:
            pass

        print(
            f"[!] Processing lease lost for chat {chat_id}; "
            f"not recording a terminal journal transition."
        )

        return

    if handled:

        # Refuse to mark an event complete while a required effect is absent.
        # This is defensive: the processing path marks each effect only after
        # its persistent write succeeded, and a failed write raises first.
        if inbound_record_ids:

            try:

                missing_effects = await asyncio.to_thread(
                    inbound_manager.missing_required_effects,
                    inbound_record_ids,
                    REQUIRED_INBOUND_EFFECTS
                )

            except Exception as error:

                print(
                    f"[-] Inbound effect verification error "
                    f"({type(error).__name__}); completion deferred."
                )

                try:
                    await asyncio.to_thread(
                        release_claim,
                        claim_token
                    )
                except Exception:
                    pass

                return

            if missing_effects:

                print(
                    f"[-] Inbound batch has incomplete required effects; "
                    f"completion deferred."
                )

                try:
                    await asyncio.to_thread(
                        inbound_manager.mark_failed,
                        inbound_record_ids,
                        inbound_token,
                        "incomplete_effects"
                    )
                except Exception:
                    pass

                try:
                    await asyncio.to_thread(
                        release_claim,
                        claim_token
                    )
                except Exception:
                    pass

                return

        # The reply queue now contains the durable record. Complete the
        # inbound journal before releasing the reply claim so a failure in
        # the latter is recovered via the queue without reprocessing.
        if inbound_record_ids:

            try:
                await asyncio.to_thread(
                    inbound_manager.mark_completed,
                    inbound_record_ids,
                    inbound_token
                )
            except Exception as inbound_error:
                print(
                    f"[-] Inbound completion error "
                    f"({type(inbound_error).__name__})."
                )

        await asyncio.to_thread(
            complete_claim,
            claim_token
        )

    else:

        # No suggestion was saved (for example, the AI request failed).
        await asyncio.to_thread(
            release_claim,
            claim_token
        )

        if inbound_record_ids:

            try:
                await asyncio.to_thread(
                    inbound_manager.mark_failed,
                    inbound_record_ids,
                    inbound_token,
                    "no_reply"
                )
            except Exception as inbound_error:
                print(
                    f"[-] Inbound failure record error "
                    f"({type(inbound_error).__name__})."
                )


async def _process_validated_batch(
    client,
    valid_events,
    claim_token=None,
    inbound_record_ids=None,
    inbound_token=None,
    inbound_records=None,
    lease_state=None
):

    chat_id = valid_events[0].chat_id

    effects_by_record = {
        record["record_id"]: dict(record.get("effects") or {})
        for record in (inbound_records or [])
    }

    abort_check = lambda: _processing_effect_allowed(lease_state)

    # -------------------------------------
    # PREPARE MESSAGE DATA
    # -------------------------------------

    messages_text = [
        event.raw_text.strip()
        for event in valid_events
    ]

    combined_message = "\n".join(
        messages_text
    )

    message_ids = [
        event.id
        for event in valid_events
    ]

    last_event = valid_events[-1]

    print("\n================================")

    print(
        f"[+] Processing chat: {chat_id}"
    )

    print(
        f"[+] Batch size: {len(valid_events)}"
    )


    # -------------------------------------
    # INITIALIZE MEMORY FILE
    # -------------------------------------

    try:

        _raise_if_processing_aborted(lease_state)

        memory_file = get_memory_file(
            chat_id
        )

        if not memory_file.exists():

            memory_data = load_memory(
                chat_id
            )

            _raise_if_processing_aborted(lease_state)

            save_memory(
                chat_id,
                memory_data
            )

            print(
                "[+] Memory file created for this chat."
            )

    except inbound_manager.InboundLeaseError:
        raise

    except Exception as error:

        print(
            f"[-] Memory initialization error ({type(error).__name__})."
        )

    # -------------------------------------
    # GET SENDER INFORMATION
    # -------------------------------------

    try:

        sender = await last_event.get_sender()

        display_name = (
            getattr(sender, "first_name", None)
            or getattr(sender, "title", None)
            or "Unknown"
        )

        username = getattr(
            sender,
            "username",
            None
        )

    except Exception:

        display_name = "Unknown"
        username = None

    # -------------------------------------
    # RECORD INCOMING MESSAGES
    # -------------------------------------

    for event in valid_events:

        record_id = inbound_manager.make_record_id(
            chat_id,
            event.id
        )

        if _effect_completed(
            effects_by_record,
            record_id,
            "profile_record"
        ):
            continue

        _raise_if_processing_aborted(lease_state)

        recorded_profile = await asyncio.to_thread(
            record_incoming_message,
            chat_id,
            display_name,
            username,
            event_key=record_id,
            abort_check=abort_check
        )

        _raise_if_processing_aborted(lease_state)

        if recorded_profile is None:
            raise inbound_manager.InboundLeaseError(
                "Profile recording was aborted before commit."
            )

        await _mark_inbound_effects(
            [record_id],
            inbound_token,
            "profile_record",
            effects_by_record
        )

    _raise_if_processing_aborted(lease_state)

    # -------------------------------------
    # GET CHAT HISTORY
    # -------------------------------------

    history = await get_chat_history(
        client,
        last_event,
        excluded_message_ids=message_ids
    )

    print(
        f"[+] Loaded {len(history)} previous messages."
    )

    # -------------------------------------
    # LOAD RECIPIENT PROFILE
    # -------------------------------------

    recipient_profile = {}

    try:

        recipient_profile = await asyncio.to_thread(
            load_user_profile,
            chat_id
        )

        if not isinstance(recipient_profile, dict):

            recipient_profile = {}

    except Exception as error:

        print(
            f"[-] Recipient profile loading error ({type(error).__name__})."
        )

    # -------------------------------------
    # UPDATE RECIPIENT PROFILE
    # -------------------------------------

    try:

        analysis_done = _all_effects_completed(
            effects_by_record,
            inbound_record_ids,
            "profile_analysis"
        )

        if not analysis_done:

            profile_due = await asyncio.to_thread(
                profile_analysis_is_due,
                recipient_profile
            )

            if profile_due:

                print(
                    "[+] Recipient profile analysis is due."
                )

                _raise_if_processing_aborted(lease_state)

                analyzed = await asyncio.to_thread(
                    analyze_user_profile,
                    chat_id,
                    history,
                    combined_message,
                    abort_check=abort_check
                )

                _raise_if_processing_aborted(lease_state)

                if analyzed:

                    await _mark_inbound_effects(
                        inbound_record_ids,
                        inbound_token,
                        "profile_analysis",
                        effects_by_record
                    )

                # پس از تحلیل، پروفایل را دوباره از فایل می‌خوانیم.
                recipient_profile = await asyncio.to_thread(
                    load_user_profile,
                    chat_id
                )

                if not isinstance(recipient_profile, dict):

                    recipient_profile = {}

    except inbound_manager.InboundLeaseError:
        raise

    except Exception as error:

        print(
            f"[-] Profile analysis error ({type(error).__name__})."
        )

    # -------------------------------------
    # LEARN EXPLICIT MEMORY
    # -------------------------------------

    for event, message in zip(valid_events, messages_text):

        record_id = inbound_manager.make_record_id(
            chat_id,
            event.id
        )

        if not _effect_completed(
            effects_by_record,
            record_id,
            "explicit_memory"
        ):

            _raise_if_processing_aborted(lease_state)

            memory_saved = await asyncio.to_thread(
                learn_explicit_memory,
                chat_id,
                message,
                event_key=record_id,
                abort_check=abort_check
            )

            _raise_if_processing_aborted(lease_state)

            if memory_saved:

                print(
                    "[+] Explicit memory updated."
                )

            await _mark_inbound_effects(
                [record_id],
                inbound_token,
                "explicit_memory",
                effects_by_record
            )

    # -------------------------------------
    # LEARN BEHAVIORAL PREFERENCES
    # -------------------------------------

    learning_history = list(history)

    for event, message in zip(
        valid_events,
        messages_text
    ):

        record_id = inbound_manager.make_record_id(
            chat_id,
            event.id
        )

        if not _effect_completed(
            effects_by_record,
            record_id,
            "behavior_learning"
        ):

            _raise_if_processing_aborted(lease_state)

            await asyncio.to_thread(
                learn_from_message,
                message,
                learning_history,
                chat_id,
                event_key=record_id,
                abort_check=abort_check
            )

            _raise_if_processing_aborted(lease_state)

            await _mark_inbound_effects(
                [record_id],
                inbound_token,
                "behavior_learning",
                effects_by_record
            )

        learning_history.append({
            "sender": "partner",
            "text": message,
            "message_id": event.id
        })

    # -------------------------------------
    # LOAD CHAT-SPECIFIC DATA
    # -------------------------------------

    try:

        learned_preferences = await asyncio.to_thread(
            load_learned_preferences,
            chat_id
        )

    except Exception as error:

        print(
            f"[-] Preference loading error ({type(error).__name__})."
        )

        learned_preferences = []

    # -------------------------------------
    # LOAD MEMORY CONTEXT
    # -------------------------------------

    try:

        memory_context = await asyncio.to_thread(
            format_memory_context,
            chat_id,
            1800,
            combined_message
        )

    except Exception as error:

        print(
            f"[-] Memory context error ({type(error).__name__})."
        )

        memory_context = ""

    # -------------------------------------
    # GENERATE REPLY
    # -------------------------------------

    # Profile analysis and context loading can be slow; extend both leases
    # before the generation call so a long queue does not lose its claim.
    await _refresh_processing_leases(
        claim_token,
        inbound_record_ids,
        inbound_token
    )
    _raise_if_processing_aborted(lease_state)

    print(
        "[+] Generating reply..."
    )

    reply = await asyncio.to_thread(
        generate_reply,
        combined_message,
        history,
        learned_preferences,
        recipient_profile,
        memory_context
    )

    if not reply:

        print(
            "[-] No reply generated!"
        )

        return

    print("[+] Suggested reply generated.")

    # Keep both leases alive across a slow generation before writing the
    # durable queue record. The queue remains authoritative either way.
    await _refresh_processing_leases(
        claim_token,
        inbound_record_ids,
        inbound_token
    )
    _raise_if_processing_aborted(lease_state)

    # -------------------------------------
    # SAVE SUGGESTION
    # -------------------------------------

    requires_human = not AUTO_REPLY

    result = add_suggestion(
        incoming_message=combined_message,
        reply=reply,
        message_id=last_event.id,
        message_ids=message_ids,
        requires_human=requires_human,
        chat_id=chat_id
    )

    if not result:

        print(
            "[-] Suggestion was not saved."
        )

        print(
            "[-] Message batch will not be sent."
        )

        return

    print(
        "[+] Suggestion added to queue."
    )

    # If the lease was lost while the queue record was being written, do not
    # attempt a Telegram send from this stale worker. Recovery will treat the
    # durable pending queue record as delivery review, never as a resend.
    _raise_if_processing_aborted(lease_state)

    # -------------------------------------
    # AUTO REPLY CHECK
    # -------------------------------------

    if not AUTO_REPLY:

        print(
            "[+] Auto-send is disabled."
        )

        print(
            "[+] Nothing was sent to Telegram."
        )

        return

    # -------------------------------------
    # UPDATE STATUS
    # -------------------------------------

    # A cancelled or expired worker must not enter the Telegram send path.
    _raise_if_processing_aborted(lease_state)

    status_updated = update_status(
        result["id"],
        "sending"
    )

    if not status_updated:

        print(
            "[-] Could not update sending status."
        )

        return

    # -------------------------------------
    # SEND REPLY
    # -------------------------------------

    try:

        print(
            "[+] Sending reply to Telegram..."
        )

        input_chat = await last_event.get_input_chat()

        sent_message = await client.send_message(
            input_chat,
            reply,
            reply_to=last_event.id
        )

    except Exception as error:

        try:

            update_status(
                result["id"],
                "send_failed"
            )

        except Exception as status_error:

            print(
                f"[-] Could not persist send_failed state "
                f"({type(status_error).__name__}); delivery remains "
                f"unconfirmed."
            )

        print(
            f"[-] Telegram send error ({type(error).__name__})."
        )

        print(
            "[-] Reply was not confirmed as sent."
        )

    else:

        # The send call returned successfully. A later status-write failure
        # must never be reported as a send failure or trigger a resend.
        try:

            update_status(
                result["id"],
                "sent"
            )

        except Exception as status_error:

            print(
                f"[-] Telegram send succeeded but sent status could not be "
                f"persisted ({type(status_error).__name__}); manual delivery "
                f"review required."
            )

        print(
            "[+] Reply sent successfully!"
        )

        print(
            f"[+] Telegram message ID: {sent_message.id}"
        )


# -----------------------------------------
# CHAT WORKER
# -----------------------------------------

async def chat_worker(
    client,
    chat_id
):

    try:

        while pending_messages.get(chat_id):

            # زمان آخرین پیام این مخاطب
            last_time = last_message_times.get(
                chat_id,
                asyncio.get_running_loop().time()
            )

            elapsed = (
                asyncio.get_running_loop().time()
                - last_time
            )

            remaining = (
                MESSAGE_BATCH_DELAY - elapsed
            )

            if remaining > 0:

                await asyncio.sleep(
                    remaining
                )

            # اگر پیام جدیدی رسیده، زمان انتظار را دوباره بررسی کن
            elapsed = (
                asyncio.get_running_loop().time()
                - last_message_times.get(chat_id, 0)
            )

            if elapsed < MESSAGE_BATCH_DELAY:
                continue

            events_batch = pending_messages.pop(
                chat_id,
                []
            )

            if not events_batch:
                break

            try:

                await process_message_batch(
                    client,
                    events_batch
                )

            except Exception as error:

                print(
                    f"[-] Batch processing error ({type(error).__name__})."
                )

    finally:

        chat_workers.pop(
            chat_id,
            None
        )

        # اگر حین پایان worker پیام جدید رسیده باشد
        if pending_messages.get(chat_id):

            chat_workers[chat_id] = asyncio.create_task(
                chat_worker(
                    client,
                    chat_id
                )
            )

        else:

            last_message_times.pop(
                chat_id,
                None
            )


# -----------------------------------------
# QUEUE INCOMING MESSAGE
# -----------------------------------------

async def queue_message(
    client,
    event
):

    if not event.is_private:
        return

    chat_id = event.chat_id
    raw_text = getattr(event, "raw_text", "") or ""

    if not isinstance(raw_text, str):
        raw_text = ""

    message = raw_text.strip()

    if not message:

        # Non-text media and empty messages are deliberately not journaled;
        # the processing path cannot produce a text reply for them.
        print(
            f"[-] Empty/non-text message ignored for chat {chat_id}."
        )

        return

    try:

        sender = await _event_sender_snapshot(event)

    except Exception:

        # Sender details are optional metadata. A failure to resolve them
        # must not discard the message before its journal record is written.
        sender = {
            "display_name": "Unknown",
            "username": None,
            "sender_id": getattr(event, "sender_id", None)
        }

    try:

        record, created = await asyncio.to_thread(
            inbound_manager.enqueue_inbound,
            chat_id,
            event.id,
            message,
            getattr(event, "date", None),
            sender
        )

    except ValueError:

        print(
            f"[-] Incoming message rejected for chat {chat_id}."
        )

        return

    except Exception as error:

        # Fail closed: the event is not placed in the in-memory queue if its
        # durable record could not be written.
        print(
            f"[-] Inbound journal error for chat {chat_id} "
            f"({type(error).__name__}); message not queued."
        )

        return

    if not created:

        print(
            f"[-] Duplicate inbound message ignored for chat {chat_id}."
        )

        return

    # The durable record exists before this append. A crash or cancellation
    # after this point leaves recoverable work in the journal.
    event._inbound_sequence = record.get("sequence")
    pending_messages.setdefault(
        chat_id,
        []
    ).append(event)

    last_message_times[chat_id] = (
        asyncio.get_running_loop().time()
    )

    print(
        f"[+] Message queued for chat {chat_id}. "
        f"Batch size: {len(pending_messages[chat_id])}"
    )

    worker = chat_workers.get(
        chat_id
    )

    if worker is None or worker.done():

        chat_workers[chat_id] = asyncio.create_task(
            chat_worker(
                client,
                chat_id
            )
        )


# -----------------------------------------
# MAIN
# -----------------------------------------

async def _run_bot():

    try:

        validate_config()

        print(
            "[+] Configuration checked."
        )

        try:

            # Validate the queue before connecting. A corrupt file must not
            # be treated as an empty queue; this read never writes or resets
            # production data. Status-aware loading also surfaces legacy
            # identity review without exposing record content.
            _queue_entries, queue_status = load_replies(with_status=True)

            _report_queue_identity_status(queue_status)

        except Exception as error:

            _abort_startup("reply queue", error)

        try:

            recovered_claims = recover_orphaned_claims()

        except Exception as error:

            # Fail closed. An unreadable claim file must never be treated as
            # an empty file or overwritten during startup recovery.
            _abort_startup("claim", error)

        if recovered_claims:

            print(
                f"[+] Recovered {recovered_claims} interrupted "
                f"processing claim(s)."
            )

        try:

            interrupted_inbound = await asyncio.to_thread(
                inbound_manager.recover_startup
            )

        except Exception as error:

            _abort_startup("inbound journal", error)

        if interrupted_inbound:

            print(
                f"[+] Found {interrupted_inbound} interrupted inbound "
                f"record(s)."
            )

        client = await connect_telegram()

        print(
            "[+] Telegram connected!"
        )

        print(
            "[+] AI reply system is active."
        )

        if AUTO_REPLY:

            print(
                "[!] AUTO-REPLY IS ENABLED!"
            )

            print(
                "[!] Generated replies will be sent automatically."
            )

        else:

            print(
                "[+] Auto-send is disabled."
            )

            print(
                "[+] Replies will only be saved as suggestions."
            )

        print(
            "[+] Monitoring all private chats..."
        )

        print(
            f"[+] Message batching delay: {MESSAGE_BATCH_DELAY} seconds"
        )

        print(
            "[+] Independent chat workers are active."
        )

        print(
            "[+] Waiting for messages..."
        )

        @client.on(
            events.NewMessage(
                incoming=True
            )
        )
        async def message_handler(event):

            try:

                await queue_message(
                    client,
                    event
                )

            except Exception as error:

                print(
                    f"[-] Message queue error ({type(error).__name__})."
                )

        try:

            await _recover_inbound_work(client)

        except Exception as error:

            _abort_startup("inbound recovery", error)

        inbound_recovery_task = asyncio.create_task(
            _inbound_recovery_loop(client)
        )

        try:

            await client.run_until_disconnected()

        finally:

            inbound_recovery_task.cancel()

            try:
                await inbound_recovery_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    except KeyboardInterrupt:

        print(
            "\n[+] Program stopped by user."
        )

    except StartupStorageError:

        # Startup must fail closed. __main__ converts this to exit code 1.
        raise

    except Exception as error:

        print(
            f"[-] Main error ({type(error).__name__})."
        )


async def main():
    """Acquire process ownership before any runtime state is read or written."""

    lock = SingleInstanceLock(INSTANCE_LOCK_PATH)
    lock.acquire()

    try:
        return await _run_bot()

    finally:
        lock.release()


# -----------------------------------------
# ENTRY POINT
# -----------------------------------------

if __name__ == "__main__":

    try:

        asyncio.run(main())

    except StartupStorageError:

        raise SystemExit(1)

    except SingleInstanceError as error:

        print(f"[-] {error}")
        raise SystemExit(1)


# -----------------------------------------
# END OF FILE
# -----------------------------------------
