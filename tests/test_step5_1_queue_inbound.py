"""Offline Step 5.1 tests for durable queues, claims, and inbound work.

All storage is redirected to a temporary directory. Telegram and Groq are
never contacted; generation is replaced at the batch boundary.
"""

import asyncio
import hashlib
import io
import json
import math
import tempfile
import time
import unittest

from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import inbound_manager
import main
import reply_manager


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _claim(token="token", chat_id=1, message_ids=None, expires_at=None,
           run_id="run"):
    return {
        "token": token,
        "chat_id": chat_id,
        "message_ids": list(message_ids or [101]),
        "created_at": datetime.now().isoformat(),
        "expires_at": (
            time.time() + 600
            if expires_at is None
            else expires_at
        ),
        "run_id": run_id
    }


class _StorageCase(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

        self.patches = [
            patch.object(
                reply_manager,
                "DATA_DIR",
                str(self.root)
            ),
            patch.object(
                reply_manager,
                "DATA_FILE",
                str(self.root / "queue.json")
            ),
            patch.object(reply_manager, "CLAIM_LOCK", reply_manager.threading.RLock()),
            patch.object(reply_manager, "QUEUE_LOCK", reply_manager.threading.RLock()),
            patch.object(inbound_manager, "INBOUND_LOCK", inbound_manager.threading.RLock()),
            patch.object(
                main,
                "INSTANCE_LOCK_PATH",
                self.root / ".bot.lock"
            ),
        ]

        for current in self.patches:
            current.start()

        self.addCleanup(self.temp.cleanup)

        for current in self.patches:
            self.addCleanup(current.stop)

        self.queue_path = self.root / "queue.json"
        self.claims_path = self.root / "processing_claims.json"
        self.inbound_path = self.root / "inbound_messages.json"

    def write_bytes(self, path, data):
        Path(path).write_bytes(data)

    def write_json(self, path, value):
        Path(path).write_text(
            json.dumps(value, ensure_ascii=False),
            encoding="utf-8"
        )


class QueueDurabilityTests(_StorageCase):

    def test_invalid_json_queue_is_preserved_and_never_overwritten(self):

        original = b'{"broken": '
        self.write_bytes(self.queue_path, original)

        with self.assertRaises(reply_manager.QueueCorruptError) as context:
            reply_manager.load_replies()

        self.assertEqual(self.queue_path.read_bytes(), original)
        backup = Path(context.exception.backup_path)
        self.assertTrue(backup.exists())
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(_sha256(backup), _sha256(self.queue_path))

        with self.assertRaises(reply_manager.QueueCorruptError):
            reply_manager.add_suggestion(
                "incoming",
                "reply",
                chat_id=1,
                message_id=1
            )

        self.assertEqual(self.queue_path.read_bytes(), original)
        self.assertEqual(len(list(self.root.glob("queue.json.corrupt.*"))), 1)

    def test_non_list_queue_is_preserved(self):

        original = b'{"chat_id": 1}'
        self.write_bytes(self.queue_path, original)

        with self.assertRaises(reply_manager.QueueCorruptError) as context:
            reply_manager.load_replies()

        self.assertEqual(self.queue_path.read_bytes(), original)
        self.assertEqual(
            Path(context.exception.backup_path).read_bytes(),
            original
        )

    def test_invalid_utf8_queue_is_preserved(self):

        original = b"\xff\xfe\x00queue"
        self.write_bytes(self.queue_path, original)

        with self.assertRaises(reply_manager.QueueCorruptError) as context:
            reply_manager.load_replies()

        self.assertEqual(self.queue_path.read_bytes(), original)
        self.assertEqual(
            Path(context.exception.backup_path).read_bytes(),
            original
        )

    def test_malformed_entries_do_not_crash_valid_operations(self):

        original = [
            None,
            42,
            {"chat_id": 1, "message_id": 10, "status": "sent"}
        ]
        self.write_json(self.queue_path, original)

        loaded, status = reply_manager.load_replies(with_status=True)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(status["status"], "recovered")
        self.assertEqual(status["invalid_entries"], 2)
        self.assertEqual(
            Path(status["backup_path"]).read_bytes(),
            self.queue_path.read_bytes()
        )

        self.assertTrue(
            reply_manager.is_message_processed(1, [10])
        )
        self.assertFalse(
            reply_manager.is_message_processed(1, [11])
        )

        added = reply_manager.add_suggestion(
            "new",
            "reply",
            chat_id=1,
            message_id=11
        )

        self.assertIsNotNone(added)
        self.assertEqual(len(reply_manager.load_replies()), 2)
        self.assertIn(b"null", Path(status["backup_path"]).read_bytes())

    def test_all_malformed_entries_are_preserved_and_blocked(self):

        original = [None, "bad", 3]
        self.write_json(self.queue_path, original)

        with self.assertRaises(reply_manager.QueueSchemaError) as context:
            reply_manager.load_replies()

        self.assertEqual(self.queue_path.read_bytes(), json.dumps(
            original,
            ensure_ascii=False
        ).encode("utf-8"))
        self.assertEqual(
            Path(context.exception.backup_path).read_bytes(),
            self.queue_path.read_bytes()
        )

    def test_queue_write_failure_preserves_previous_file(self):

        reply_manager.save_replies([
            {"id": "old", "chat_id": 1, "message_id": 1, "status": "sent"}
        ])
        before = self.queue_path.read_bytes()

        with patch.object(
            reply_manager.os,
            "replace",
            side_effect=OSError("disk full")
        ):

            with self.assertRaises(reply_manager.QueueIOError):
                reply_manager.add_suggestion(
                    "incoming",
                    "reply",
                    chat_id=1,
                    message_id=2
                )

        self.assertEqual(self.queue_path.read_bytes(), before)
        self.assertEqual(len(reply_manager.load_replies()), 1)
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_concurrent_queue_writes_do_not_lose_entries(self):

        def add(number):
            return reply_manager.add_suggestion(
                "incoming",
                "reply",
                chat_id=1,
                message_id=number
            )

        with __import__("concurrent.futures").futures.ThreadPoolExecutor(
            max_workers=8
        ) as executor:
            results = list(executor.map(add, range(20)))

        self.assertEqual(len([item for item in results if item]), 20)
        self.assertEqual(len(reply_manager.load_replies()), 20)
        ids = {
            item["message_id"]
            for item in reply_manager.load_replies()
        }
        self.assertEqual(ids, set(range(20)))

    def test_missing_and_empty_queue_are_distinguishable(self):

        missing, missing_status = reply_manager.load_replies(with_status=True)
        self.assertEqual(missing, [])
        self.assertEqual(missing_status["status"], "missing")

        self.write_json(self.queue_path, [])
        empty, empty_status = reply_manager.load_replies(with_status=True)
        self.assertEqual(empty, [])
        self.assertEqual(empty_status["status"], "empty")


class ClaimDurabilityTests(_StorageCase):

    def test_invalid_json_claims_are_preserved(self):

        original = b'{"claims": ['
        self.write_bytes(self.claims_path, original)

        with self.assertRaises(reply_manager.ClaimsCorruptError) as context:
            reply_manager._load_claims()

        self.assertEqual(self.claims_path.read_bytes(), original)
        backup = Path(context.exception.backup_path)
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(_sha256(backup), _sha256(self.claims_path))

    def test_non_dict_claim_records_are_preserved_and_valid_claims_kept(self):

        claim = _claim()
        original_value = [None, "bad", claim]
        self.write_json(self.claims_path, original_value)
        original_bytes = self.claims_path.read_bytes()

        loaded, status = reply_manager._load_claims(with_status=True)

        self.assertEqual(loaded, [claim])
        self.assertEqual(status["status"], "recovered")
        self.assertEqual(status["invalid_entries"], 2)
        self.assertEqual(
            Path(status["backup_path"]).read_bytes(),
            original_bytes
        )

    def test_invalid_utf8_claims_are_preserved(self):

        original = b"\xff\xfeclaims"
        self.write_bytes(self.claims_path, original)

        with self.assertRaises(reply_manager.ClaimsCorruptError) as context:
            reply_manager._load_claims()

        self.assertEqual(self.claims_path.read_bytes(), original)
        self.assertEqual(
            Path(context.exception.backup_path).read_bytes(),
            original
        )

    def test_startup_recovery_cannot_overwrite_unreadable_claims(self):

        original = b"not json"
        self.write_bytes(self.claims_path, original)

        with self.assertRaises(reply_manager.ClaimsCorruptError):
            reply_manager.recover_orphaned_claims()

        self.assertEqual(self.claims_path.read_bytes(), original)

    def test_missing_and_empty_claims_are_distinguishable(self):

        missing, missing_status = reply_manager._load_claims(
            with_status=True
        )
        self.assertEqual(missing, [])
        self.assertEqual(missing_status["status"], "missing")

        self.write_json(self.claims_path, [])
        empty, empty_status = reply_manager._load_claims(
            with_status=True
        )
        self.assertEqual(empty, [])
        self.assertEqual(empty_status["status"], "empty")

    def test_invalid_claim_timestamp_is_preserved(self):

        bad = _claim(expires_at="not-a-number")
        self.write_json(self.claims_path, [bad])
        original = self.claims_path.read_bytes()

        with self.assertRaises(reply_manager.ClaimsSchemaError) as context:
            reply_manager._load_claims()

        self.assertEqual(self.claims_path.read_bytes(), original)
        self.assertEqual(
            Path(context.exception.backup_path).read_bytes(),
            original
        )


class Event:
    def __init__(self, chat_id, message_id, text="hello", private=True,
                 date=None, name="Alice", username="alice"):
        self.chat_id = chat_id
        self.id = message_id
        self.raw_text = text
        self.is_private = private
        self.date = date or datetime.now()
        self.sender_id = 500
        self._name = name
        self._username = username

    async def get_sender(self):
        return SimpleNamespace(
            first_name=self._name,
            username=self._username,
            id=self.sender_id
        )

    async def get_input_chat(self):
        return self.chat_id


class InboundWorkTests(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inbound_path = self.root / "inbound_messages.json"

        self.patches = [
            patch.object(
                reply_manager,
                "DATA_DIR",
                str(self.root)
            ),
            patch.object(
                reply_manager,
                "DATA_FILE",
                str(self.root / "queue.json")
            ),
            patch.object(reply_manager, "QUEUE_LOCK", reply_manager.threading.RLock()),
            patch.object(reply_manager, "CLAIM_LOCK", reply_manager.threading.RLock()),
            patch.object(inbound_manager, "INBOUND_LOCK", inbound_manager.threading.RLock()),
            patch.object(main, "MESSAGE_BATCH_DELAY", 0.01),
            patch.object(
                main,
                "INSTANCE_LOCK_PATH",
                self.root / ".bot.lock"
            ),
        ]

        for current in self.patches:
            current.start()

            # Remove the patch after async teardown work is complete.
            self.addCleanup(current.stop)

        main.pending_messages.clear()
        main.last_message_times.clear()
        main.chat_workers.clear()

    async def asyncTearDown(self):

        for task in list(main.chat_workers.values()):
            task.cancel()

        await asyncio.gather(
            *list(main.chat_workers.values()),
            return_exceptions=True
        )

        main.pending_messages.clear()
        main.last_message_times.clear()
        main.chat_workers.clear()

        self.temp.cleanup()

    def write_json(self, path, value):

        Path(path).write_text(
            json.dumps(value, ensure_ascii=False),
            encoding="utf-8"
        )

    async def test_inbound_is_persisted_before_in_memory_append(self):

        original = inbound_manager.enqueue_inbound
        checks = []

        def wrapped(*args, **kwargs):
            record, created = original(*args, **kwargs)
            checks.append(
                main.pending_messages.get(record["chat_id"], [])
            )
            return record, created

        with patch.object(
            main,
            "chat_worker",
            new=AsyncMock()
        ), patch.object(
            inbound_manager,
            "enqueue_inbound",
            side_effect=wrapped
        ):
            await main.queue_message(None, Event(77, 1))

        self.assertEqual(checks, [[]])
        record = inbound_manager.get_record(77, 1)
        self.assertIsNotNone(record)
        self.assertEqual(record["state"], "pending")
        self.assertEqual(len(main.pending_messages[77]), 1)

    async def test_duplicate_chat_message_does_not_create_duplicate_record(self):

        with patch.object(main, "chat_worker", new=AsyncMock()):
            await main.queue_message(None, Event(77, 1))
            await main.queue_message(None, Event(77, 1))

        records = inbound_manager.load_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(len(main.pending_messages[77]), 1)

    async def test_same_message_id_in_different_chats_is_independent(self):

        inbound_manager.enqueue_inbound(1, 55, "one")
        inbound_manager.enqueue_inbound(2, 55, "two")

        self.assertEqual(
            inbound_manager.get_record(1, 55)["text"],
            "one"
        )
        self.assertEqual(
            inbound_manager.get_record(2, 55)["text"],
            "two"
        )

    async def test_per_chat_order_is_preserved_after_recovery(self):

        inbound_manager.enqueue_inbound(1, 30, "first")
        inbound_manager.enqueue_inbound(1, 10, "second")
        inbound_manager.enqueue_inbound(2, 20, "other")

        ready = inbound_manager.ready_records(chat_id=1)

        self.assertEqual([item["message_id"] for item in ready], [30, 10])
        self.assertEqual([item["sequence"] for item in ready], [1, 2])
        self.assertEqual(
            inbound_manager.ready_records(chat_id=2)[0]["message_id"],
            20
        )

    async def test_ai_failure_moves_record_to_retry_wait(self):

        inbound_manager.enqueue_inbound(1, 100, "hello")

        async def fail(client, events, claim_token, **kwargs):
            raise RuntimeError("provider down")

        with patch.object(
            main,
            "_process_validated_batch",
            side_effect=fail
        ):
            with self.assertRaises(RuntimeError):
                await main.process_message_batch(
                    None,
                    [Event(1, 100)]
                )

        record = inbound_manager.get_record(1, 100)
        self.assertEqual(record["state"], "retry_wait")
        self.assertEqual(record["attempts"], 1)
        self.assertGreater(record["next_attempt_at"], time.time())
        self.assertEqual(reply_manager.load_replies(), [])
        self.assertEqual(reply_manager._load_claims(), [])

    async def test_cancellation_keeps_record_and_releases_claim(self):

        inbound_manager.enqueue_inbound(1, 101, "hello")

        async def cancel(client, events, claim_token, **kwargs):
            raise asyncio.CancelledError()

        with patch.object(
            main,
            "_process_validated_batch",
            side_effect=cancel
        ):
            with self.assertRaises(asyncio.CancelledError):
                await main.process_message_batch(
                    None,
                    [Event(1, 101)]
                )

        record = inbound_manager.get_record(1, 101)
        self.assertEqual(record["state"], "retry_wait")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(reply_manager._load_claims(), [])

    async def test_queue_persistence_failure_does_not_complete_work(self):

        reply_manager.save_replies([
            {"id": "old", "chat_id": 1, "message_id": 1, "status": "sent"}
        ])
        before = Path(reply_manager.DATA_FILE).read_bytes()
        inbound_manager.enqueue_inbound(1, 102, "hello")

        async def save_but_fail(client, events, claim_token, **kwargs):
            reply_manager.add_suggestion(
                "incoming",
                "reply",
                chat_id=1,
                message_id=102
            )

        with patch.object(
            main,
            "_process_validated_batch",
            side_effect=save_but_fail
        ), patch.object(
            reply_manager,
            "save_replies",
            side_effect=OSError("disk full")
        ):
            with self.assertRaises(OSError):
                await main.process_message_batch(
                    None,
                    [Event(1, 102)]
                )

        self.assertEqual(
            Path(reply_manager.DATA_FILE).read_bytes(),
            before
        )
        record = inbound_manager.get_record(1, 102)
        self.assertEqual(record["state"], "retry_wait")
        self.assertEqual(record["attempts"], 1)
        self.assertEqual(reply_manager._load_claims(), [])

    async def test_successful_queue_persistence_completes_inbound_record(self):

        inbound_manager.enqueue_inbound(1, 103, "hello")

        async def succeed(client, events, claim_token, **kwargs):
            reply_manager.add_suggestion(
                "incoming",
                "reply",
                chat_id=1,
                message_ids=[103]
            )
            inbound_manager.mark_effects_completed(
                kwargs["inbound_record_ids"],
                kwargs["inbound_token"],
                list(main.REQUIRED_INBOUND_EFFECTS)
            )

        with patch.object(
            main,
            "_process_validated_batch",
            side_effect=succeed
        ):
            await main.process_message_batch(
                None,
                [Event(1, 103)]
            )

        record = inbound_manager.get_record(1, 103)
        self.assertEqual(record["state"], "completed")
        self.assertEqual(reply_manager.load_replies()[0]["message_ids"], [103])
        self.assertEqual(reply_manager._load_claims(), [])
        self.assertEqual(inbound_manager.ready_records(), [])

    async def test_pending_records_are_recovered_after_restart(self):

        inbound_manager.enqueue_inbound(1, 104, "hello")

        inbound_manager.recover_startup(run_id="new-process")
        ready = inbound_manager.ready_records()

        self.assertEqual(len(ready), 1)
        self.assertEqual(ready[0]["message_id"], 104)
        self.assertEqual(ready[0]["state"], "pending")

        inbound_manager.recover_startup(run_id="new-process")
        self.assertEqual(len(inbound_manager.ready_records()), 1)

    async def test_processing_lease_from_previous_run_is_recovered(self):

        inbound_manager.enqueue_inbound(1, 115, "hello")
        inbound_manager.claim_for_messages(1, [115])
        self.assertEqual(
            inbound_manager.get_record(1, 115)["state"],
            "processing"
        )

        inbound_manager.recover_startup(
            run_id="new-process",
            now=time.time()
        )

        record = inbound_manager.get_record(1, 115)
        self.assertEqual(record["state"], "retry_wait")
        self.assertEqual(record["attempts"], 1)
        self.assertIn(
            record["record_id"],
            [
                item["record_id"]
                for item in inbound_manager.ready_records()
            ]
        )

    async def test_schema_fields_and_stable_record_identity(self):

        inbound_manager.enqueue_inbound(1, 116, "hello")

        record = inbound_manager.get_record(1, 116)

        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["record_id"], "1:116")
        self.assertEqual(record["sequence"], 1)
        self.assertEqual(record["chat_id"], 1)
        self.assertEqual(record["message_id"], 116)
        self.assertEqual(record["text"], "hello")
        self.assertEqual(record["state"], "pending")
        self.assertEqual(record["attempts"], 0)

        for key in (
            "message_date",
            "sender",
            "created_at",
            "updated_at",
            "lease_token",
            "lease_run_id",
            "lease_expires_at",
            "next_attempt_at",
            "last_error",
            "completed_at",
            "dead_letter_at"
        ):
            self.assertIn(key, record)

    async def test_mismatched_record_identity_is_rejected(self):

        inbound_manager.enqueue_inbound(1, 119, "hello")
        records = inbound_manager.load_records()
        records[0]["record_id"] = "9:9"
        journal = Path(inbound_manager.get_inbound_file())
        journal.write_text(
            json.dumps(records, ensure_ascii=False),
            encoding="utf-8"
        )
        original = journal.read_bytes()

        with self.assertRaises(inbound_manager.InboundSchemaError) as context:
            inbound_manager.load_records()

        self.assertEqual(journal.read_bytes(), original)
        self.assertEqual(
            Path(context.exception.backup_path).read_bytes(),
            original
        )

        with self.assertRaises(inbound_manager.InboundSchemaError):
            inbound_manager.save_records(records)

    async def test_retry_backoff_is_bounded(self):

        inbound_manager.enqueue_inbound(1, 117, "hello")
        first_claim = inbound_manager.claim_for_messages(1, [117])
        before = time.time()
        inbound_manager.mark_failed(
            ["1:117"],
            first_claim["token"],
            "first"
        )

        first = inbound_manager.get_record(1, 117)
        first_delay = first["next_attempt_at"] - before
        self.assertGreaterEqual(first_delay, 4.5)
        self.assertLessEqual(first_delay, 5.5)

        records = inbound_manager.load_records()
        records[0]["next_attempt_at"] = 0
        inbound_manager.save_records(records)

        second_claim = inbound_manager.claim_for_messages(1, [117])
        before = time.time()
        inbound_manager.mark_failed(
            ["1:117"],
            second_claim["token"],
            "second"
        )

        second = inbound_manager.get_record(1, 117)
        second_delay = second["next_attempt_at"] - before
        self.assertGreaterEqual(second_delay, 9.5)
        self.assertLessEqual(second_delay, 10.5)
        self.assertEqual(second["state"], "retry_wait")

    async def test_startup_aborts_before_connect_on_corrupt_queue(self):

        Path(reply_manager.DATA_FILE).write_bytes(b'{"broken": ')

        with patch.object(
            main,
            "validate_config"
        ), patch.object(
            main,
            "connect_telegram",
            new=AsyncMock()
        ) as connect:
            with self.assertRaises(main.StartupStorageError):
                await main.main()

        connect.assert_not_awaited()
        self.assertEqual(
            Path(reply_manager.DATA_FILE).read_bytes(),
            b'{"broken": '
        )

    async def test_sender_resolution_failure_does_not_drop_message(self):

        class FailingSenderEvent(Event):
            async def get_sender(self):
                raise RuntimeError("sender unavailable")

        with patch.object(main, "chat_worker", new=AsyncMock()):
            await main.queue_message(
                None,
                FailingSenderEvent(1, 120, text="hello")
            )

        record = inbound_manager.get_record(1, 120)
        self.assertIsNotNone(record)
        self.assertEqual(record["sender"]["display_name"], "Unknown")
        self.assertEqual(len(main.pending_messages[1]), 1)

    async def test_journal_write_failure_does_not_append_in_memory(self):

        with patch.object(
            main,
            "chat_worker",
            new=AsyncMock()
        ), patch.object(
            inbound_manager,
            "enqueue_inbound",
            side_effect=inbound_manager.InboundIOError("disk full")
        ):
            await main.queue_message(None, Event(1, 118))

        self.assertEqual(main.pending_messages, {})
        self.assertIsNone(inbound_manager.get_record(1, 118))

    async def test_expired_processing_lease_is_recovered(self):

        inbound_manager.enqueue_inbound(1, 105, "hello")
        claimed = inbound_manager.claim_for_messages(
            1,
            [105],
            ttl_seconds=1
        )
        self.assertEqual(len(claimed["claimed"]), 1)

        inbound_manager.recover_expired_leases(
            now=time.time() + 2
        )

        record = inbound_manager.get_record(1, 105)
        self.assertEqual(record["state"], "retry_wait")
        self.assertEqual(record["attempts"], 1)

    async def test_live_processing_lease_blocks_duplicate_claim(self):

        inbound_manager.enqueue_inbound(1, 106, "hello")
        first = inbound_manager.claim_for_messages(1, [106])
        second = inbound_manager.claim_for_messages(1, [106])

        self.assertEqual(len(first["claimed"]), 1)
        self.assertEqual(second["claimed"], [])
        self.assertEqual(second["blocked_ids"], [106])

    async def test_completed_record_is_not_reprocessed(self):

        inbound_manager.enqueue_inbound(1, 107, "hello")
        claim = inbound_manager.claim_for_messages(1, [107])
        inbound_manager.mark_completed(["1:107"], claim["token"])

        again = inbound_manager.claim_for_messages(1, [107])

        self.assertEqual(again["claimed"], [])
        self.assertEqual(again["blocked_ids"], [107])
        self.assertEqual(inbound_manager.ready_records(), [])

    async def test_retry_limit_creates_preserved_dead_letter(self):

        inbound_manager.enqueue_inbound(1, 108, "hello")
        original = Path(inbound_manager.get_inbound_file()).read_bytes()

        for attempt in range(1, 4):

            claim = inbound_manager.claim_for_messages(1, [108])
            self.assertEqual(len(claim["claimed"]), 1)
            inbound_manager.mark_failed(
                ["1:108"],
                claim["token"],
                "transient"
            )

            if attempt < 3:
                records = inbound_manager.load_records()
                records[0]["next_attempt_at"] = 0
                inbound_manager.save_records(records)

        record = inbound_manager.get_record(1, 108)
        self.assertEqual(record["state"], "dead_letter")
        self.assertEqual(record["attempts"], 3)
        self.assertIsNotNone(record["dead_letter_at"])
        self.assertIn(b"dead_letter", Path(
            inbound_manager.get_inbound_file()
        ).read_bytes())
        self.assertNotEqual(
            original,
            Path(inbound_manager.get_inbound_file()).read_bytes()
        )

    async def test_failure_in_one_chat_does_not_block_another(self):

        inbound_manager.enqueue_inbound(1, 109, "bad")
        inbound_manager.enqueue_inbound(2, 109, "good")

        async def process(client, events, claim_token, **kwargs):

            if events[0].chat_id == 1:
                raise RuntimeError("chat one failed")

            reply_manager.add_suggestion(
                "good",
                "ok",
                chat_id=2,
                message_ids=[109]
            )
            inbound_manager.mark_effects_completed(
                kwargs["inbound_record_ids"],
                kwargs["inbound_token"],
                list(main.REQUIRED_INBOUND_EFFECTS)
            )

        with patch.object(
            main,
            "_process_validated_batch",
            side_effect=process
        ):
            with self.assertRaises(RuntimeError):
                await main.process_message_batch(None, [Event(1, 109)])

            await main.process_message_batch(None, [Event(2, 109)])

        self.assertEqual(
            inbound_manager.get_record(1, 109)["state"],
            "retry_wait"
        )
        self.assertEqual(
            inbound_manager.get_record(2, 109)["state"],
            "completed"
        )
        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_empty_and_non_private_messages_are_not_journaled(self):

        with patch.object(main, "chat_worker", new=AsyncMock()):
            await main.queue_message(None, Event(1, 110, text="   "))
            await main.queue_message(
                None,
                Event(1, 111, text="hello", private=False)
            )

        self.assertIsNone(inbound_manager.get_record(1, 110))
        self.assertIsNone(inbound_manager.get_record(1, 111))
        self.assertEqual(main.pending_messages, {})
        self.assertEqual(inbound_manager.load_records(), [])

    async def test_recovered_event_preserves_identity_and_text(self):

        inbound_manager.enqueue_inbound(
            1,
            112,
            "recovered text",
            datetime(2026, 1, 2, 3, 4, 5),
            {
                "display_name": "Alice",
                "username": "alice",
                "sender_id": 5
            }
        )
        record = inbound_manager.get_record(1, 112)
        event = main.RecoveredEvent(record)

        self.assertEqual(event.chat_id, 1)
        self.assertEqual(event.id, 112)
        self.assertEqual(event.raw_text, "recovered text")
        self.assertEqual(event.date.year, 2026)
        sender = await event.get_sender()
        self.assertEqual(sender.first_name, "Alice")
        self.assertEqual(await event.get_input_chat(), 1)

    async def test_recovery_scheduling_is_idempotent(self):

        inbound_manager.enqueue_inbound(1, 113, "hello")
        record = inbound_manager.ready_records()[0]

        client = SimpleNamespace()

        with patch.object(main, "chat_worker", new=AsyncMock()):

            scheduled_first = main._schedule_recovered_record(record, client)
            scheduled_second = main._schedule_recovered_record(record, client)

        self.assertTrue(scheduled_first)
        self.assertFalse(scheduled_second)
        self.assertEqual(len(main.pending_messages[1]), 1)

    async def test_corrupt_inbound_journal_is_preserved_and_fails_closed(self):

        original = b'{"broken": '
        Path(inbound_manager.get_inbound_file()).write_bytes(original)

        with self.assertRaises(inbound_manager.InboundCorruptError) as context:
            inbound_manager.load_records()

        self.assertEqual(
            Path(inbound_manager.get_inbound_file()).read_bytes(),
            original
        )
        self.assertEqual(
            Path(context.exception.backup_path).read_bytes(),
            original
        )

        with self.assertRaises(inbound_manager.InboundCorruptError):
            inbound_manager.enqueue_inbound(1, 114, "hello")

        self.assertEqual(
            Path(inbound_manager.get_inbound_file()).read_bytes(),
            original
        )

    async def test_inbound_lease_token_is_required_for_every_transition(self):

        inbound_manager.enqueue_inbound(1, 120, "hello")
        record_id = "1:120"
        claim = inbound_manager.claim_for_messages(1, [120])
        token = claim["token"]
        self.assertTrue(token)
        self.assertEqual(
            inbound_manager.get_record(1, 120)["lease_token"],
            token
        )

        # Missing and incorrect owners must fail before any state change.
        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.mark_completed([record_id], None)

        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.mark_completed([record_id], "wrong-token")

        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.mark_failed([record_id], "wrong-token")

        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.release_records([record_id], "wrong-token")

        self.assertEqual(
            inbound_manager.get_record(1, 120)["state"],
            "processing"
        )

        self.assertEqual(
            inbound_manager.mark_completed([record_id], token),
            1
        )
        self.assertEqual(
            inbound_manager.get_record(1, 120)["state"],
            "completed"
        )

        # Terminal records are idempotent: no state changes and no error.
        self.assertEqual(
            inbound_manager.mark_completed([record_id], token),
            0
        )

    async def test_expired_lease_token_is_not_authoritative(self):

        inbound_manager.enqueue_inbound(1, 135, "hello")
        claim = inbound_manager.claim_for_messages(1, [135])
        records = inbound_manager.load_records()

        for record in records:

            if record["record_id"] == "1:135":
                record["lease_expires_at"] = time.time() - 10

        inbound_manager.save_records(records)

        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.mark_completed(
                ["1:135"],
                claim["token"]
            )

        self.assertEqual(
            inbound_manager.get_record(1, 135)["state"],
            "processing"
        )

    async def test_one_claim_token_is_shared_atomically_by_the_batch(self):

        for message_id in (121, 122):
            inbound_manager.enqueue_inbound(1, message_id, "hello")

        claim = inbound_manager.claim_for_messages(1, [121, 122])
        ids = [f"1:{message_id}" for message_id in (121, 122)]
        token = claim["token"]
        self.assertEqual(
            {inbound_manager.get_record(1, mid)["lease_token"]
             for mid in (121, 122)},
            {token}
        )
        self.assertTrue(
            inbound_manager.refresh_leases(ids, token, ttl_seconds=60)
        )
        self.assertEqual(
            inbound_manager.release_records(ids, token, "retry"),
            2
        )
        self.assertEqual(
            {inbound_manager.get_record(1, mid)["state"]
             for mid in (121, 122)},
            {"retry_wait"}
        )

    async def test_mismatched_token_in_one_record_rejects_whole_transition(self):

        for message_id in (133, 134):
            inbound_manager.enqueue_inbound(1, message_id, "hello")

        claim = inbound_manager.claim_for_messages(1, [133, 134])
        token = claim["token"]
        records = inbound_manager.load_records()

        for record in records:

            if record["record_id"] == "1:134":
                record["lease_token"] = "different-owner"

        inbound_manager.save_records(records)

        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.mark_completed(
                ["1:133", "1:134"],
                token
            )

        self.assertEqual(
            inbound_manager.get_record(1, 133)["state"],
            "processing"
        )
        self.assertEqual(
            inbound_manager.get_record(1, 134)["state"],
            "processing"
        )

    async def test_stale_lease_cannot_complete_after_recovery(self):

        inbound_manager.enqueue_inbound(1, 123, "hello")
        claim = inbound_manager.claim_for_messages(1, [123], ttl_seconds=1)
        token = claim["token"]

        inbound_manager.recover_expired_leases(now=time.time() + 2)
        self.assertEqual(
            inbound_manager.get_record(1, 123)["state"],
            "retry_wait"
        )

        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.mark_completed(["1:123"], token)

    async def test_batch_starts_heartbeat_for_durable_inbound_lease(self):

        inbound_manager.enqueue_inbound(1, 132, "hello")
        heartbeat = AsyncMock()

        with patch.object(
            main,
            "_lease_heartbeat",
            new=heartbeat
        ), patch.object(
            main,
            "_process_validated_batch",
            new=AsyncMock(return_value=None)
        ):
            await main.process_message_batch(None, [Event(1, 132)])

        heartbeat.assert_called_once()
        args = heartbeat.call_args.args
        self.assertEqual(args[1], ["1:132"])
        self.assertTrue(args[2])
        self.assertTrue(args[3] > 0)
        self.assertEqual(
            args[4],
            {"lost": False, "cancelled": False, "error": None}
        )

    async def test_heartbeat_renews_live_inbound_lease(self):

        inbound_manager.enqueue_inbound(1, 124, "hello")
        claim = inbound_manager.claim_for_messages(1, [124])
        token = claim["token"]
        before = inbound_manager.get_record(1, 124)["lease_expires_at"]
        state = {"lost": False}

        heartbeat = asyncio.create_task(
            main._lease_heartbeat(
                None,
                ["1:124"],
                token,
                0.01,
                state
            )
        )

        try:
            await asyncio.sleep(0.05)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

        self.assertFalse(state["lost"])
        after = inbound_manager.get_record(1, 124)["lease_expires_at"]
        self.assertGreater(after, before)
        self.assertEqual(
            inbound_manager.get_record(1, 124)["state"],
            "processing"
        )

    async def test_heartbeat_marks_state_lost_when_lease_cannot_renew(self):

        inbound_manager.enqueue_inbound(1, 125, "hello")
        claim = inbound_manager.claim_for_messages(1, [125])
        token = claim["token"]
        inbound_manager.mark_completed(["1:125"], token)
        state = {"lost": False}

        heartbeat = asyncio.create_task(
            main._lease_heartbeat(
                None,
                ["1:125"],
                token,
                0.01,
                state
            )
        )

        await asyncio.sleep(0.05)
        await asyncio.gather(heartbeat, return_exceptions=True)

        self.assertTrue(state["lost"])
        self.assertEqual(state["error"], "inbound_lease_lost")

    async def test_recovered_event_is_inserted_by_durable_sequence(self):

        inbound_manager.enqueue_inbound(1, 130, "older")
        inbound_manager.enqueue_inbound(1, 131, "newer")
        older = inbound_manager.get_record(1, 130)
        newer = inbound_manager.get_record(1, 131)
        self.assertLess(older["sequence"], newer["sequence"])

        newer_event = main.RecoveredEvent(newer)
        main.pending_messages[1] = [newer_event]
        main.last_message_times[1] = (
            asyncio.get_running_loop().time() - 1
        )

        with patch.object(main, "chat_worker", new=AsyncMock()):
            scheduled = main._schedule_recovered_record(older, None)

        self.assertTrue(scheduled)
        self.assertEqual(
            [event.id for event in main.pending_messages[1]],
            [130, 131]
        )

    async def test_empty_enqueue_is_rejected_without_creating_journal(self):

        with self.assertRaises(ValueError):
            inbound_manager.enqueue_inbound(1, 126, "")

        with self.assertRaises(ValueError):
            inbound_manager.enqueue_inbound(1, 127, "   ")

        self.assertEqual(inbound_manager.load_records(), [])
        self.assertFalse(self.inbound_path.exists())

    async def test_empty_pending_record_is_preserved_and_dead_lettered(self):

        record, _ = inbound_manager.enqueue_inbound(
            1,
            128,
            "private-original-text"
        )
        record["text"] = ""
        self.write_json(self.inbound_path, [record])
        original = self.inbound_path.read_bytes()

        with redirect_stdout(io.StringIO()) as output:
            inbound_manager.recover_startup()

        recovered = inbound_manager.get_record(1, 128)
        self.assertEqual(recovered["state"], "dead_letter")
        self.assertEqual(
            recovered["last_error"],
            "empty_text_quarantined"
        )
        self.assertEqual(self.inbound_path.read_bytes() != original, True)
        backups = list(
            self.root.glob("inbound_messages.json.corrupt.*")
        )
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)
        self.assertNotIn("private-original-text", output.getvalue())
        self.assertEqual(inbound_manager.ready_records(), [])

    async def test_identity_review_is_visible_and_not_reprocessed(self):

        record, _ = inbound_manager.enqueue_inbound(1, 129, "hello")
        record_id = record["record_id"]

        self.assertEqual(
            inbound_manager.mark_identity_review(
                [record_id],
                reason="queue_identity_ambiguous"
            ),
            1
        )
        self.assertEqual(
            inbound_manager.get_record(1, 129)["last_error"],
            "queue_identity_ambiguous"
        )
        self.assertEqual(
            inbound_manager.state_counts()["identity_review"],
            1
        )
        self.assertNotIn(
            record_id,
            [item["record_id"] for item in inbound_manager.ready_records()]
        )

    async def test_dead_letter_report_contains_counts_and_ids_only(self):

        inbound_manager.enqueue_inbound(1, 140, "secret message")
        claim = inbound_manager.claim_for_messages(1, [140])

        with patch.object(inbound_manager, "MAX_INBOUND_ATTEMPTS", 1), \
             redirect_stdout(io.StringIO()) as output:
            inbound_manager.mark_failed(
                ["1:140"],
                claim["token"],
                "permanent"
            )

        summary = inbound_manager.dead_letter_summary()
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["records"][0]["record_id"], "1:140")
        self.assertEqual(
            set(summary["records"][0]),
            {"record_id", "attempts", "last_error", "dead_letter_at"}
        )
        self.assertIn("1:140", output.getvalue())
        self.assertIn("dead_letter", output.getvalue())
        self.assertNotIn("secret message", output.getvalue())

    async def test_startup_storage_failure_aborts_main(self):

        with patch.object(
            main,
            "load_replies",
            side_effect=reply_manager.QueueCorruptError("bad queue")
        ), patch.object(main, "validate_config"):
            with self.assertRaises(main.StartupStorageError):
                await main.main()

    async def test_claim_and_inbound_startup_failures_abort_main(self):

        with patch.object(main, "validate_config"), patch.object(
            main,
            "load_replies",
            return_value=[]
        ), patch.object(
            main,
            "recover_orphaned_claims",
            side_effect=reply_manager.ClaimsCorruptError("bad claims")
        ):
            with self.assertRaises(main.StartupStorageError):
                await main.main()

        with patch.object(main, "validate_config"), patch.object(
            main,
            "load_replies",
            return_value=[]
        ), patch.object(
            main,
            "recover_orphaned_claims",
            return_value=0
        ), patch.object(
            inbound_manager,
            "recover_startup",
            side_effect=inbound_manager.InboundCorruptError("bad journal")
        ):
            with self.assertRaises(main.StartupStorageError):
                await main.main()


class HardeningStorageTests(_StorageCase):

    def test_preservation_collision_never_deletes_or_overwrites_existing(self):

        source = self.root / "queue.json"
        source.write_bytes(b"source")
        stamp = "20260101T000000000000"
        token = "deadbeefcafe"
        candidate = Path(
            f"{source}.corrupt.{stamp}.{token}"
        )
        candidate.write_bytes(b"pre-existing")

        fake_datetime = SimpleNamespace(
            now=lambda: SimpleNamespace(
                strftime=lambda fmt: stamp
            )
        )

        with patch.object(
            reply_manager,
            "datetime",
            fake_datetime
        ), patch.object(
            reply_manager.uuid,
            "uuid4",
            return_value=SimpleNamespace(hex=token)
        ):
            backup = reply_manager._preserve_bytes(
                str(source),
                b"replacement bytes",
                "corrupt",
                reply_manager.QueuePreservationError
            )

        expected = Path(f"{source}.corrupt.{stamp}.{token}.1")
        self.assertEqual(Path(backup), expected)
        self.assertEqual(candidate.read_bytes(), b"pre-existing")
        self.assertEqual(expected.read_bytes(), b"replacement bytes")
        self.assertEqual(source.read_bytes(), b"source")

    def test_identity_report_and_apply_are_opt_in_and_preserve_original(self):

        entries = [
            {
                "id": "canonical",
                "chat_id": 1,
                "message_id": 10,
                "message_ids": [10],
                "status": "sent"
            },
            {
                "id": "legacy-one",
                "message_id": 11,
                "status": "sent"
            },
            {
                "id": "legacy-multi",
                "message_ids": [12, 13],
                "status": "pending"
            },
            {
                "id": "unusable",
                "status": "pending"
            }
        ]
        self.write_json(self.queue_path, entries)
        original = self.queue_path.read_bytes()

        report = reply_manager.queue_identity_report()
        self.assertEqual(report["total"], 4)
        self.assertEqual(report["canonical"], 1)
        self.assertEqual(report["manual_review"], 3)
        self.assertEqual(report["missing_chat_id"], 2)
        self.assertEqual(report["missing_message_ids"], 1)

        dry_run = reply_manager.reconcile_queue_file(
            str(self.queue_path),
            evidence={"11": 2},
            apply=False
        )
        self.assertFalse(dry_run["applied"])
        self.assertEqual(dry_run["reconciled"], 1)
        self.assertEqual(self.queue_path.read_bytes(), original)

        applied = reply_manager.reconcile_queue_file(
            str(self.queue_path),
            evidence={"11": 2},
            apply=True
        )
        self.assertTrue(applied["applied"])
        self.assertTrue(Path(applied["backup_path"]).exists())
        self.assertEqual(
            Path(applied["backup_path"]).read_bytes(),
            original
        )
        updated = json.loads(self.queue_path.read_text(encoding="utf-8"))
        by_id = {item["id"]: item for item in updated}
        self.assertEqual(str(by_id["legacy-one"]["chat_id"]), "2")
        self.assertEqual(
            by_id["legacy-one"]["identity_reconciled_by"],
            "explicit_message_id_evidence"
        )
        self.assertNotIn("chat_id", by_id["legacy-multi"])
        self.assertNotIn("chat_id", by_id["unusable"])
        self.assertEqual(len(updated), 4)

    def test_ambiguous_legacy_identity_blocks_dedup_and_claim(self):

        self.write_json(
            self.queue_path,
            [{"id": "legacy", "message_id": 21, "status": "sent"}]
        )
        original = self.queue_path.read_bytes()

        with self.assertRaises(reply_manager.QueueIdentityError):
            reply_manager.is_message_processed(1, [21])

        with self.assertRaises(reply_manager.QueueIdentityError):
            reply_manager.claim_new_messages(1, [21])

        with self.assertRaises(reply_manager.QueueIdentityError):
            reply_manager.add_suggestion(
                "a",
                "b",
                chat_id=1,
                message_id=21
            )

        self.assertEqual(self.queue_path.read_bytes(), original)
        self.assertEqual(len(reply_manager.load_replies()), 1)

    def test_non_finite_claim_lease_is_rejected_and_ttl_is_safe(self):

        valid = _claim("live")
        invalid = _claim("infinite", expires_at=float("inf"))
        self.write_json(self.claims_path, [valid, invalid])

        claims, status = reply_manager._load_claims(with_status=True)
        self.assertEqual([claim["token"] for claim in claims], ["live"])
        self.assertEqual(status["status"], "recovered")
        self.assertTrue(Path(status["backup_path"]).exists())
        self.assertFalse(reply_manager._is_valid_claim(invalid))
        self.assertFalse(
            reply_manager._is_valid_claim(
                _claim("nan", expires_at=float("nan"))
            )
        )

        token = reply_manager.claim_messages(
            1,
            [22],
            ttl_seconds=float("inf")
        )
        self.assertTrue(token)
        claims = reply_manager._load_claims()
        created = next(
            claim for claim in claims if claim["token"] == token
        )
        self.assertTrue(math.isfinite(created["expires_at"]))

        self.assertTrue(
            reply_manager.refresh_claim(token, float("nan"))
        )
        refreshed = next(
            claim for claim in reply_manager._load_claims()
            if claim["token"] == token
        )
        self.assertTrue(math.isfinite(refreshed["expires_at"]))

    def test_unreadable_existing_state_is_not_overwritten(self):

        valid_entry = {
            "id": "new",
            "chat_id": 1,
            "message_id": 30,
            "status": "pending"
        }

        queue_original = b'{"broken": '
        self.write_bytes(self.queue_path, queue_original)
        with self.assertRaises(reply_manager.QueueCorruptError):
            reply_manager.save_replies([valid_entry])
        self.assertEqual(self.queue_path.read_bytes(), queue_original)
        self.assertEqual(
            len(list(self.root.glob("queue.json.corrupt.*"))),
            1
        )

        record, _ = inbound_manager.enqueue_inbound(1, 31, "hello")
        inbound_original = b'{"broken": '
        self.write_bytes(self.inbound_path, inbound_original)
        with self.assertRaises(inbound_manager.InboundCorruptError):
            inbound_manager.save_records([record])
        self.assertEqual(
            self.inbound_path.read_bytes(),
            inbound_original
        )
        self.assertEqual(
            len(list(self.root.glob("inbound_messages.json.corrupt.*"))),
            1
        )

        claims_original = b'{"broken": '
        self.write_bytes(self.claims_path, claims_original)
        with self.assertRaises(reply_manager.ClaimsCorruptError):
            reply_manager._save_claims([_claim("safe")])
        self.assertEqual(self.claims_path.read_bytes(), claims_original)
        self.assertEqual(
            len(list(self.root.glob("processing_claims.json.corrupt.*"))),
            1
        )

    def test_repeated_unreadable_state_raises_the_original_type(self):

        self.write_bytes(self.queue_path, b'{"broken": ')
        for _ in range(2):
            with self.assertRaises(reply_manager.QueueCorruptError):
                reply_manager.load_replies()

        self.write_bytes(self.claims_path, b'{"broken": ')
        for _ in range(2):
            with self.assertRaises(reply_manager.ClaimsCorruptError):
                reply_manager._load_claims()

        self.write_bytes(self.inbound_path, b'{"broken": ')
        for _ in range(2):
            with self.assertRaises(inbound_manager.InboundCorruptError):
                inbound_manager.load_records()

    def test_directory_creation_errors_are_typed(self):

        with patch.object(
            reply_manager.os,
            "makedirs",
            side_effect=OSError("denied")
        ):
            with self.assertRaises(reply_manager.QueueIOError):
                reply_manager.load_replies()

        with patch.object(
            reply_manager.os,
            "makedirs",
            side_effect=OSError("denied")
        ):
            with self.assertRaises(reply_manager.QueueIOError):
                reply_manager._write_replies_path(
                    str(self.queue_path),
                    []
                )

        with patch.object(
            reply_manager.os,
            "makedirs",
            side_effect=OSError("denied")
        ):
            with self.assertRaises(reply_manager.ClaimsIOError):
                reply_manager._save_claims(
                    [_claim("typed")],
                    validate_existing=False
                )

        with patch.object(
            inbound_manager.os,
            "makedirs",
            side_effect=OSError("denied")
        ):
            with self.assertRaises(inbound_manager.InboundIOError):
                inbound_manager._save_records_locked([])

    def test_parent_directory_fsync_is_attempted_after_replace(self):

        with patch.object(
            reply_manager,
            "_fsync_directory",
            return_value=True
        ) as fsync:
            reply_manager._write_replies_path(
                str(self.queue_path),
                []
            )

        fsync.assert_called_once_with(str(self.root))

        with patch.object(
            reply_manager,
            "_fsync_directory",
            return_value=True
        ) as fsync:
            reply_manager._save_claims(
                [_claim("fsync")],
                validate_existing=False
            )

        fsync.assert_called_once_with(str(self.root))

        with patch.object(
            reply_manager,
            "_fsync_directory",
            return_value=True
        ) as fsync:
            inbound_manager._save_records_locked([])

        fsync.assert_called_once_with(str(self.root))

    def test_delivery_report_flags_stranded_and_uncertain_without_mutation(self):

        entries = [
            {
                "id": "pending-auto",
                "chat_id": 1,
                "message_id": 40,
                "status": "pending",
                "requires_human": False
            },
            {
                "id": "sending-auto",
                "chat_id": 1,
                "message_id": 41,
                "status": "sending",
                "requires_human": False
            },
            {
                "id": "sent-auto",
                "chat_id": 1,
                "message_id": 42,
                "status": "sent",
                "requires_human": False
            },
            {
                "id": "failed-auto",
                "chat_id": 1,
                "message_id": 43,
                "status": "send_failed",
                "requires_human": False
            },
            {
                "id": "human-pending",
                "chat_id": 1,
                "message_id": 44,
                "status": "pending",
                "requires_human": True
            }
        ]
        before = json.loads(json.dumps(entries))
        report = reply_manager.delivery_report(entries)
        stranded = reply_manager.stranded_auto_replies(entries)

        self.assertEqual(report["pending"], 1)
        self.assertEqual(report["sending"], 1)
        self.assertEqual(report["sent"], 1)
        self.assertEqual(report["send_failed"], 1)
        self.assertEqual(report["stranded_pending"], 1)
        self.assertEqual(report["uncertain_sending"], 1)
        self.assertEqual(
            {item["status"] for item in stranded},
            {"pending", "sending"}
        )
        self.assertEqual(entries, before)


if __name__ == "__main__":
    unittest.main()
