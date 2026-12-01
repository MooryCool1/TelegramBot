"""Offline Phase 2.2 hardening tests.

Covers startup queue identity visibility and the explicit all-ID processed
predicate. All storage is redirected to a temporary directory; Telegram,
Groq, and network APIs are never contacted.
"""

import io
import json
import tempfile
import unittest

from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

import inbound_manager
import main
import reply_manager


class _QueueFixture:

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.queue_path = self.root / "queue.json"

        self.patches = [
            patch.object(reply_manager, "DATA_DIR", str(self.root)),
            patch.object(reply_manager, "DATA_FILE", str(self.queue_path)),
            patch.object(
                reply_manager,
                "CLAIM_LOCK",
                reply_manager.threading.RLock()
            ),
            patch.object(
                reply_manager,
                "QUEUE_LOCK",
                reply_manager.threading.RLock()
            ),
            patch.object(
                inbound_manager,
                "INBOUND_LOCK",
                inbound_manager.threading.RLock()
            ),
        ]

        for current in self.patches:
            current.start()
            self.addCleanup(current.stop)

        self.addCleanup(self.temp.cleanup)

    def write_queue(self, entries):

        self.queue_path.write_text(
            json.dumps(entries, ensure_ascii=False),
            encoding="utf-8"
        )

    def capture_report(self, status):

        output = io.StringIO()

        with redirect_stdout(output):
            main._report_queue_identity_status(status)

        return output.getvalue()


class StartupQueueReportingTests(_QueueFixture, unittest.TestCase):

    def test_report_has_counts_and_never_contains_record_content(self):

        self.write_queue([
            {
                "id": "canonical",
                "chat_id": 987654321,
                "message_id": 10,
                "incoming_message": "TOP_SECRET_MESSAGE",
                "suggested_reply": "TOP_SECRET_REPLY"
            },
            {
                "id": "legacy",
                "message_id": 11,
                "incoming_message": "LEGACY_SECRET"
            },
            {
                "id": "unusable",
                "incoming_message": "UNUSABLE_SECRET"
            }
        ])

        before = self.queue_path.read_bytes()
        _, status = reply_manager.load_replies(with_status=True)
        output = self.capture_report(status)

        self.assertEqual(self.queue_path.read_bytes(), before)
        self.assertIn("3 total entries", output)
        self.assertIn("canonical=1", output)
        self.assertIn("ambiguous=1", output)
        self.assertIn("unusable=1", output)
        self.assertIn("manual identity review: 2", output)
        self.assertIn("No automatic repair", output)

        for forbidden in (
            "TOP_SECRET",
            "LEGACY_SECRET",
            "UNUSABLE_SECRET",
            "987654321"
        ):
            self.assertNotIn(forbidden, output)

    def test_report_surfaces_invalid_records_without_content(self):

        status = {
            "status": "recovered",
            "entries": 2,
            "invalid_entries": 1,
            "canonical_entries": 1,
            "ambiguous_entries": 1,
            "unusable_entries": 0,
            "identity_review_entries": 1
        }

        output = self.capture_report(status)

        self.assertIn("3 total entries", output)
        self.assertIn("(2 valid, 1 invalid)", output)
        self.assertIn("1 invalid queue record(s)", output)
        self.assertIn("manual identity review: 1", output)


class ProcessedIdentityTests(_QueueFixture, unittest.TestCase):

    def test_empty_input_is_false_for_both_predicates(self):

        self.write_queue([
            {"id": "one", "chat_id": 1, "message_id": 10}
        ])

        self.assertFalse(reply_manager.is_message_processed(1, []))
        self.assertFalse(reply_manager.are_messages_processed(1, []))

    def test_one_id_matches(self):

        self.write_queue([
            {"id": "one", "chat_id": 1, "message_id": 10}
        ])

        self.assertTrue(reply_manager.is_message_processed(1, [10]))
        self.assertTrue(reply_manager.are_messages_processed(1, [10]))
        self.assertFalse(reply_manager.is_message_processed(1, [11]))
        self.assertFalse(reply_manager.are_messages_processed(1, [11]))

    def test_multiple_ids_complete_across_entries(self):

        self.write_queue([
            {"id": "one", "chat_id": 1, "message_id": 10},
            {"id": "two", "chat_id": 1, "message_id": 11}
        ])

        self.assertTrue(
            reply_manager.are_messages_processed(1, [10, 11])
        )

    def test_multiple_ids_in_one_entry_complete(self):

        self.write_queue([
            {
                "id": "batch",
                "chat_id": 1,
                "message_ids": [10, 11]
            }
        ])

        self.assertTrue(
            reply_manager.are_messages_processed(1, [10, 11])
        )

    def test_partial_match_is_false_for_all_id_predicate(self):

        self.write_queue([
            {"id": "one", "chat_id": 1, "message_id": 10}
        ])

        # The legacy predicate deliberately keeps its any-ID behavior.
        self.assertTrue(
            reply_manager.is_message_processed(1, [10, 11])
        )
        self.assertFalse(
            reply_manager.are_messages_processed(1, [10, 11])
        )

    def test_ambiguous_identity_raises_for_both_predicates(self):

        self.write_queue([
            {"id": "legacy", "message_id": 10}
        ])

        with self.assertRaises(reply_manager.QueueIdentityError):
            reply_manager.is_message_processed(1, [10])

        with self.assertRaises(reply_manager.QueueIdentityError):
            reply_manager.are_messages_processed(1, [10])

    def test_ambiguous_duplicate_still_requires_review(self):

        self.write_queue([
            {"id": "canonical", "chat_id": 1, "message_id": 10},
            {"id": "legacy", "message_id": 10}
        ])

        with self.assertRaises(reply_manager.QueueIdentityError):
            reply_manager.are_messages_processed(1, [10])


class StartupFlowTests(_QueueFixture, unittest.IsolatedAsyncioTestCase):

    async def test_review_status_is_reported_and_does_not_abort_startup(self):

        status = {
            "status": "review_required",
            "entries": 3,
            "invalid_entries": 0,
            "canonical_entries": 1,
            "ambiguous_entries": 1,
            "unusable_entries": 1,
            "identity_review_entries": 2
        }

        connect = AsyncMock(side_effect=RuntimeError("stop after queue report"))
        output = io.StringIO()

        with patch.object(main, "validate_config"), patch.object(
            main,
            "load_replies",
            return_value=([], status)
        ) as load, patch.object(
            main,
            "recover_orphaned_claims",
            return_value=0
        ), patch.object(
            inbound_manager,
            "recover_startup",
            return_value=0
        ), patch.object(
            main,
            "connect_telegram",
            new=connect
        ), redirect_stdout(output):

            # The injected connection failure is intentionally swallowed by
            # _run_bot(); startup must reach the connection step despite the
            # review records, rather than aborting the queue load.
            await main._run_bot()

        load.assert_called_once_with(with_status=True)
        connect.assert_awaited_once()
        self.assertIn("3 total entries", output.getvalue())
        self.assertIn("manual identity review: 2", output.getvalue())
        self.assertNotIn("Fatal reply queue", output.getvalue())


if __name__ == "__main__":

    unittest.main()
