"""Offline Step 5.2 reliability tests.

Covers per-event effect idempotency, partial-failure resume, cancellation
guards, and the OS-level single-instance lock. No Telegram or Groq calls are
made; all storage is redirected to temporary directories.
"""

import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Direct execution puts tests/ on sys.path[0]. Add the project root so the
# documented "python -B tests/test_step5_2_reliability.py" command imports
# the same modules as "python -m unittest tests.test_step5_2_reliability".
if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(0, str(PROJECT_ROOT))


import inbound_manager
import instance_lock
import learning_engine
import main
import memory
import reply_manager
import user_profiles


class Event:
    def __init__(self, chat_id, message_id, text="hello"):
        self.chat_id = chat_id
        self.id = message_id
        self.raw_text = text
        self.is_private = True
        self.get_sender = AsyncMock(
            return_value=SimpleNamespace(
                first_name="Test",
                username=None
            )
        )
        self.get_input_chat = AsyncMock(return_value=chat_id)


class _ReliabilityCase(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):

        main.pending_messages.clear()
        main.chat_workers.clear()
        main.last_message_times.clear()

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.users = self.root / "users"
        self.queue_path = self.root / "queue.json"
        self.claims_path = self.root / "processing_claims.json"
        self.inbound_path = self.root / "inbound_messages.json"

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
            patch.object(memory, "USERS_DIR", self.users),
            patch.object(learning_engine, "USERS_DIR", self.users),
            patch.object(learning_engine, "DATA_DIR", self.root),
            patch.object(
                learning_engine,
                "LEGACY_FILE",
                self.root / "learned_preferences.json"
            ),
            patch.object(user_profiles, "DATA_DIR", str(self.users)),
            patch.object(main, "INSTANCE_LOCK_PATH", self.root / ".bot.lock"),
            patch.object(main, "AUTO_REPLY", False),
            patch.object(
                main,
                "get_chat_history",
                AsyncMock(return_value=[])
            ),
            patch.object(main, "generate_reply", return_value="پاسخ"),
            patch.object(main, "profile_analysis_is_due", return_value=False),
            patch.object(inbound_manager, "RETRY_BASE_SECONDS", 0),
            patch.object(inbound_manager, "RETRY_MAX_SECONDS", 0),
        ]

        for current in self.patches:
            current.start()
            self.addCleanup(current.stop)

        self.addCleanup(self.temp.cleanup)

    def _enqueue(self, chat_id, message_id, text):
        return inbound_manager.enqueue_inbound(
            chat_id,
            message_id,
            text
        )

    async def _process(self, chat_id, message_id, text, event=None):
        return await main.process_message_batch(
            None,
            [event or Event(chat_id, message_id, text)]
        )

    def _profile(self, chat_id):
        return user_profiles.load_user_profile(chat_id)

    def _memories(self, chat_id):
        return memory.load_memory(chat_id)["memories"]


class IdempotencyTests(_ReliabilityCase):

    async def test_effects_are_recorded_and_replay_does_nothing(self):

        self._enqueue(1, 201, "remember my name is Sam")

        await self._process(1, 201, "remember my name is Sam")

        record = inbound_manager.get_record(1, 201)
        self.assertEqual(record["state"], "completed")
        self.assertEqual(
            set(record["effects"]),
            set(main.REQUIRED_INBOUND_EFFECTS)
        )
        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 1)
        self.assertEqual(len(self._memories(1)), 1)
        self.assertEqual(len(reply_manager.load_replies()), 1)

        await self._process(1, 201, "remember my name is Sam")

        record = inbound_manager.get_record(1, 201)
        self.assertEqual(record["state"], "completed")
        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 1)
        self.assertEqual(len(self._memories(1)), 1)
        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_partial_failure_resumes_without_duplicate_memory(self):

        text = "remember my name is Sam"
        self._enqueue(1, 202, text)

        with patch.object(
            main,
            "learn_from_message",
            side_effect=learning_engine.LearningPersistenceError("offline")
        ):
            with self.assertRaises(learning_engine.LearningPersistenceError):
                await self._process(1, 202, text)

        record = inbound_manager.get_record(1, 202)
        self.assertEqual(record["state"], "retry_wait")
        self.assertIn("profile_record", record["effects"])
        self.assertIn("explicit_memory", record["effects"])
        self.assertNotIn("behavior_learning", record["effects"])
        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 1)
        self.assertEqual(len(self._memories(1)), 1)

        await self._process(1, 202, text)

        record = inbound_manager.get_record(1, 202)
        self.assertEqual(record["state"], "completed")
        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 1)
        self.assertEqual(len(self._memories(1)), 1)
        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_failed_preference_save_is_retryable_once(self):

        text = "keep replies short"
        self._enqueue(1, 203, text)

        with patch.object(
            learning_engine,
            "save_learned_preferences",
            return_value=False
        ):
            with self.assertRaises(learning_engine.LearningPersistenceError):
                await self._process(1, 203, text)

        self.assertEqual(
            inbound_manager.get_record(1, 203)["state"],
            "retry_wait"
        )
        self.assertEqual(learning_engine.load_learned_preferences(1), [])

        await self._process(1, 203, text)

        preferences = learning_engine.load_learned_preferences(1)
        self.assertEqual(len(preferences), 1)
        self.assertEqual(preferences[0]["category"], "message_length")
        self.assertIn("source_event", preferences[0])
        self.assertEqual(
            inbound_manager.get_record(1, 203)["state"],
            "completed"
        )

    async def test_profile_analysis_effect_is_not_repeated_on_retry(self):

        text = "hello"
        self._enqueue(1, 210, text)
        analysis_calls = []

        def analyze(*args, **kwargs):
            analysis_calls.append(1)
            return True

        with patch.object(
            main,
            "profile_analysis_is_due",
            return_value=True
        ), patch.object(
            main,
            "analyze_user_profile",
            side_effect=analyze
        ), patch.object(
            main,
            "learn_from_message",
            side_effect=learning_engine.LearningPersistenceError("offline")
        ):
            with self.assertRaises(learning_engine.LearningPersistenceError):
                await self._process(1, 210, text)

        self.assertEqual(len(analysis_calls), 1)
        self.assertIn(
            "profile_analysis",
            inbound_manager.get_record(1, 210)["effects"]
        )

        await self._process(1, 210, text)

        self.assertEqual(len(analysis_calls), 1)
        self.assertEqual(
            inbound_manager.get_record(1, 210)["state"],
            "completed"
        )

    async def test_behavior_event_is_processed_once(self):

        history = [
            {"sender": "partner", "text": "یک جوک بگو"},
            {"sender": "me", "text": "جوک", "message_id": 9}
        ]

        first = learning_engine.learn_from_behavior(
            "خخخ",
            history,
            1,
            event_key="1:501"
        )
        second = learning_engine.learn_from_behavior(
            "خخخ",
            history,
            1,
            event_key="1:501"
        )

        state = learning_engine._load_behavior_observations(1)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(state["humor_positive"], 1)
        self.assertEqual(state["processed_events"], ["1:501"])
        self.assertIsNone(state["pending_event"])

    async def test_same_text_for_two_recipients_stays_isolated(self):

        text = "remember my name is Sam"
        self._enqueue(1, 204, text)
        self._enqueue(2, 204, text)

        await self._process(1, 204, text)
        await self._process(2, 204, text)

        self.assertEqual(len(self._memories(1)), 1)
        self.assertEqual(len(self._memories(2)), 1)
        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 1)
        self.assertEqual(self._profile(2)["stats"]["incoming_messages"], 1)
        self.assertEqual(len(reply_manager.load_replies()), 2)

    async def test_identical_text_with_distinct_ids_is_not_deduplicated(self):

        text = "remember my name is Sam"
        self._enqueue(1, 205, text)
        self._enqueue(1, 206, text)

        await self._process(1, 205, text)
        await self._process(1, 206, text)

        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 2)
        self.assertEqual(len(self._memories(1)), 1)
        self.assertEqual(len(reply_manager.load_replies()), 2)

    async def test_corrupt_effect_ledger_fails_closed_and_is_preserved(self):

        self._enqueue(1, 207, "hello")
        original = self.inbound_path.read_bytes()
        parsed = json.loads(original.decode("utf-8"))
        parsed[0]["effects"] = {"profile_record": "not-a-dict"}
        broken = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        self.inbound_path.write_bytes(broken)

        with self.assertRaises(inbound_manager.InboundSchemaError):
            inbound_manager.load_records()

        self.assertEqual(self.inbound_path.read_bytes(), broken)

    async def test_effects_survive_completion_and_legacy_records_are_readable(self):

        self._enqueue(1, 208, "hello")
        claim = inbound_manager.claim_for_messages(1, [208])
        token = claim["token"]
        record_id = claim["claimed"][0]["record_id"]

        inbound_manager.mark_effects_completed(
            [record_id], token, ["profile_record"]
        )
        inbound_manager.mark_completed([record_id], token)

        record = inbound_manager.get_record(1, 208)
        self.assertEqual(record["state"], "completed")
        self.assertIn("profile_record", record["effects"])

        legacy = {
            "schema_version": 1,
            "record_id": "1:299",
            "chat_id": 1,
            "message_id": 299,
            "text": "legacy",
            "state": "pending",
            "attempts": 0,
            "sequence": 1,
            "created_at": inbound_manager._iso_now(),
            "updated_at": inbound_manager._iso_now()
        }
        self.inbound_path.write_text(
            json.dumps([legacy]),
            encoding="utf-8"
        )
        self.assertEqual(
            inbound_manager.missing_required_effects(
                ["1:299"],
                main.REQUIRED_INBOUND_EFFECTS
            ),
            {}
        )

    async def test_profile_and_memory_event_keys_are_idempotent(self):

        first = user_profiles.record_incoming_message(
            1,
            "Test",
            None,
            event_key="1:401"
        )
        second = user_profiles.record_incoming_message(
            1,
            "Test",
            None,
            event_key="1:401"
        )

        self.assertIsNotNone(first)
        self.assertEqual(
            second["stats"]["incoming_messages"],
            1
        )

        self.assertIsNone(
            user_profiles.record_incoming_message(
                2,
                "Test",
                None,
                event_key="2:402",
                abort_check=lambda: False
            )
        )
        self.assertFalse(
            (self.users / "2" / "profile.json").exists()
        )

        memory.add_memory(
            1,
            "preferred_name",
            "Sam",
            source_event="1:403",
            evidence="remember my name is Sam"
        )
        memory.add_memory(
            1,
            "preferred_name",
            "Alex",
            correction=True,
            source_event="1:404",
            evidence="actually my name is Alex"
        )

        items = self._memories(1)
        by_content = {item["content"]: item for item in items}
        self.assertEqual(by_content["Sam"]["status"], "superseded")
        self.assertEqual(by_content["Alex"]["status"], "active")

        memory.add_memory(
            1,
            "preferred_name",
            "Sam",
            source_event="1:403",
            evidence="remember my name is Sam"
        )

        items = self._memories(1)
        by_content = {item["content"]: item for item in items}
        self.assertEqual(by_content["Sam"]["status"], "superseded")
        self.assertEqual(by_content["Alex"]["status"], "active")

    async def test_preference_source_event_preserves_correction(self):

        learning_engine.add_learned_preference(
            1,
            "message_length",
            "short replies",
            confidence=0.85,
            evidence="keep replies short",
            source_event="1:405"
        )
        learning_engine.add_learned_preference(
            1,
            "message_length",
            "detailed replies",
            confidence=0.9,
            evidence="actually give me detailed answers",
            correction=True,
            source_event="1:406"
        )

        learning_engine.add_learned_preference(
            1,
            "message_length",
            "short replies",
            confidence=0.85,
            evidence="keep replies short",
            source_event="1:405"
        )

        active = [
            item
            for item in learning_engine.load_learned_preferences(1)
            if learning_engine.preference_is_active(item)
        ]

        self.assertEqual(len(active), 1)
        self.assertIn("detailed", active[0]["content"])

    async def test_stale_effect_transition_is_rejected(self):

        self._enqueue(1, 209, "hello")
        claim = inbound_manager.claim_for_messages(1, [209])
        token = claim["token"]
        record_id = claim["claimed"][0]["record_id"]

        with self.assertRaises(inbound_manager.InboundLeaseError):
            inbound_manager.mark_effects_completed(
                [record_id], "wrong-token", ["profile_record"]
            )

        self.assertEqual(
            inbound_manager.get_record(1, 209)["effects"],
            {}
        )


class BehaviorRecoveryTests(_ReliabilityCase):

    def _history(self, message_id):

        return [
            {"sender": "partner", "text": "یک جوک بگو"},
            {"sender": "me", "text": "جوک", "message_id": message_id}
        ]

    def _seed_pending(
        self,
        chat_id=1,
        event_key="1:219",
        count=1,
        seen_id=100
    ):

        state = learning_engine._default_behavior()
        state["humor_positive"] = count
        state["seen"] = [seen_id]
        state["pending_event"] = event_key

        self.assertTrue(
            learning_engine._save_behavior_observations(chat_id, state)
        )

    def _behavior(self, chat_id):

        return learning_engine._load_behavior_observations(chat_id)

    def test_pending_a_is_finalized_before_event_b(self):

        self._seed_pending(count=2)

        result = learning_engine.learn_from_behavior(
            "خخخ",
            self._history(101),
            1,
            event_key="1:220"
        )

        state = self._behavior(1)
        preferences = learning_engine.load_learned_preferences(1)

        self.assertTrue(result)
        self.assertEqual(
            state["processed_events"],
            ["1:219", "1:220"]
        )
        self.assertIsNone(state["pending_event"])
        self.assertEqual(state["humor_positive"], 0)
        self.assertEqual(preferences[-1]["source_event"], "1:220")

    def test_explicit_preference_still_wins_after_pending_recovery(self):

        self._seed_pending(count=2)

        learning_engine.add_learned_preference(
            1,
            "humor",
            "مخاطب شوخی را دوست ندارد.",
            confidence=0.9,
            evidence="لطفا شوخی نکن",
            source_event="1:218"
        )

        result = learning_engine.learn_from_behavior(
            "خخخ",
            self._history(101),
            1,
            event_key="1:220"
        )

        state = self._behavior(1)
        preferences = learning_engine.load_learned_preferences(1)

        self.assertFalse(result)
        self.assertEqual(
            state["processed_events"],
            ["1:219", "1:220"]
        )
        self.assertIsNone(state["pending_event"])
        self.assertEqual(state["humor_positive"], 0)
        self.assertEqual(preferences[-1]["source_event"], "1:218")

    async def test_event_b_is_not_completed_until_pending_a_resolves(self):

        self._seed_pending(count=2)
        self._enqueue(1, 220, "خخخ")
        history = self._history(101)
        original_save = learning_engine._save_behavior_observations
        save_calls = []

        def fail_first_save(chat_id, data):

            save_calls.append(1)

            if len(save_calls) == 1:
                return False

            return original_save(chat_id, data)

        with patch.object(
            main,
            "get_chat_history",
            AsyncMock(return_value=history)
        ), patch.object(
            learning_engine,
            "_save_behavior_observations",
            side_effect=fail_first_save
        ):
            with self.assertRaises(learning_engine.LearningPersistenceError):
                await self._process(1, 220, "خخخ")

        record = inbound_manager.get_record(1, 220)
        pending_state = self._behavior(1)

        self.assertEqual(record["state"], "retry_wait")
        self.assertNotIn("behavior_learning", record["effects"])
        self.assertEqual(pending_state["pending_event"], "1:219")
        self.assertEqual(pending_state["processed_events"], [])

        with patch.object(
            main,
            "get_chat_history",
            AsyncMock(return_value=history)
        ):
            await self._process(1, 220, "خخخ")

        record = inbound_manager.get_record(1, 220)
        state = self._behavior(1)
        preferences = learning_engine.load_learned_preferences(1)

        self.assertEqual(record["state"], "completed")
        self.assertIn("behavior_learning", record["effects"])
        self.assertEqual(
            state["processed_events"],
            ["1:219", "1:220"]
        )
        self.assertIsNone(state["pending_event"])
        self.assertEqual(preferences[-1]["source_event"], "1:220")

    async def test_event_b_recovery_leaves_event_a_ledger_pending(self):

        self._seed_pending(count=2)
        self._enqueue(1, 219, "یک جوک بگو")
        self._enqueue(1, 220, "خخخ")
        history = self._history(101)

        with patch.object(
            main,
            "get_chat_history",
            AsyncMock(return_value=history)
        ):
            await self._process(1, 220, "خخخ")

        record_a = inbound_manager.get_record(1, 219)
        record_b = inbound_manager.get_record(1, 220)

        self.assertEqual(record_b["state"], "completed")
        self.assertEqual(record_a["state"], "pending")
        self.assertEqual(record_a["effects"], {})

        with patch.object(
            main,
            "get_chat_history",
            AsyncMock(return_value=history)
        ):
            await self._process(1, 219, "یک جوک بگو")

        record_a = inbound_manager.get_record(1, 219)

        self.assertEqual(record_a["state"], "completed")
        self.assertIn("behavior_learning", record_a["effects"])

    def test_pending_event_survives_reload_without_double_count(self):

        self._seed_pending(count=1, event_key="1:219", seen_id=100)

        loaded = self._behavior(1)

        self.assertEqual(loaded["pending_event"], "1:219")
        self.assertEqual(loaded["humor_positive"], 1)

        first = learning_engine.learn_from_behavior(
            "خخخ",
            self._history(100),
            1,
            event_key="1:219"
        )
        second = learning_engine.learn_from_behavior(
            "خخخ",
            self._history(100),
            1,
            event_key="1:219"
        )

        state = self._behavior(1)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(state["humor_positive"], 1)
        self.assertEqual(state["processed_events"], ["1:219"])
        self.assertIsNone(state["pending_event"])

    def test_pending_events_are_isolated_per_chat(self):

        self._seed_pending(
            chat_id=1,
            event_key="1:219",
            count=2,
            seen_id=100
        )

        result = learning_engine.learn_from_behavior(
            "خخخ",
            self._history(201),
            2,
            event_key="2:219"
        )

        chat_one = self._behavior(1)
        chat_two = self._behavior(2)

        self.assertTrue(result)
        self.assertEqual(chat_one["pending_event"], "1:219")
        self.assertEqual(chat_one["processed_events"], [])
        self.assertEqual(chat_one["humor_positive"], 2)
        self.assertEqual(chat_two["processed_events"], ["2:219"])
        self.assertIsNone(chat_two["pending_event"])

        learning_engine.learn_from_behavior(
            "خخخ",
            self._history(101),
            1,
            event_key="1:220"
        )

        chat_one = self._behavior(1)

        self.assertEqual(
            chat_one["processed_events"],
            ["1:219", "1:220"]
        )
        self.assertIsNone(chat_one["pending_event"])

    def test_behavior_save_failure_does_not_discard_observation(self):

        behavior_file = learning_engine._behavior_file(1)

        with patch.object(
            learning_engine,
            "_save_behavior_observations",
            return_value=False
        ):
            with self.assertRaises(learning_engine.LearningPersistenceError):
                learning_engine.learn_from_behavior(
                    "خخخ",
                    self._history(101),
                    1,
                    event_key="1:219"
                )

        self.assertFalse(behavior_file.exists())

        result = learning_engine.learn_from_behavior(
            "خخخ",
            self._history(101),
            1,
            event_key="1:219"
        )

        state = self._behavior(1)

        self.assertTrue(result)
        self.assertEqual(state["humor_positive"], 1)
        self.assertEqual(state["processed_events"], ["1:219"])

    def test_abort_after_observation_leaves_pending_recoverable(self):

        allowed = {"value": True}
        original_save = learning_engine._save_behavior_observations

        def save_then_abort(chat_id, data):

            result = original_save(chat_id, data)
            allowed["value"] = False
            return result

        with patch.object(
            learning_engine,
            "_save_behavior_observations",
            side_effect=save_then_abort
        ):
            result = learning_engine.learn_from_behavior(
                "خخخ",
                self._history(101),
                1,
                event_key="1:219",
                abort_check=lambda: allowed["value"]
            )

        state = self._behavior(1)

        self.assertFalse(result)
        self.assertEqual(state["humor_positive"], 1)
        self.assertEqual(state["pending_event"], "1:219")
        self.assertEqual(state["processed_events"], [])

        allowed["value"] = True

        result = learning_engine.learn_from_behavior(
            "خخخ",
            self._history(101),
            1,
            event_key="1:219",
            abort_check=lambda: allowed["value"]
        )

        state = self._behavior(1)

        self.assertTrue(result)
        self.assertEqual(state["humor_positive"], 1)
        self.assertEqual(state["processed_events"], ["1:219"])
        self.assertIsNone(state["pending_event"])


class CancellationTests(_ReliabilityCase):

    async def test_cancelled_worker_does_not_start_profile_write(self):

        self._enqueue(1, 301, "hello")
        started = threading.Event()
        release = threading.Event()
        ended = threading.Event()
        marker = self.root / "profile-write-marker"

        def blocking_profile(
            chat_id,
            display_name=None,
            username=None,
            event_key=None,
            abort_check=None
        ):
            started.set()
            try:
                release.wait(2)
                if abort_check and not abort_check():
                    return None
                marker.write_text("written", encoding="utf-8")
            finally:
                ended.set()
            return None

        task = asyncio.create_task(self._process(1, 301, "hello"))

        with patch.object(main, "record_incoming_message", blocking_profile):
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()

            for _ in range(200):
                if inbound_manager.get_record(1, 301)["state"] == "retry_wait":
                    break
                await asyncio.sleep(0.005)

            release.set()

            with suppress(asyncio.CancelledError):
                await task

            self.assertTrue(await asyncio.to_thread(ended.wait, 2))

        self.assertFalse(marker.exists())
        self.assertEqual(
            inbound_manager.get_record(1, 301)["state"],
            "retry_wait"
        )
        self.assertEqual(reply_manager.load_replies(), [])

    async def test_cancellation_after_profile_effect_keeps_one_counter(self):

        text = "remember my name is Sam"
        self._enqueue(1, 302, text)
        started = threading.Event()
        release = threading.Event()
        ended = threading.Event()

        def blocking_memory(
            chat_id,
            message,
            event_key=None,
            abort_check=None
        ):
            started.set()
            try:
                release.wait(2)
                if abort_check and not abort_check():
                    return False
            finally:
                ended.set()
            return False

        with patch.object(main, "learn_explicit_memory", blocking_memory):
            task = asyncio.create_task(self._process(1, 302, text))
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()

            for _ in range(200):
                if inbound_manager.get_record(1, 302)["state"] == "retry_wait":
                    break
                await asyncio.sleep(0.005)

            release.set()

            with suppress(asyncio.CancelledError):
                await task

            self.assertTrue(await asyncio.to_thread(ended.wait, 2))

        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 1)
        self.assertEqual(self._memories(1), [])

        await self._process(1, 302, text)

        self.assertEqual(self._profile(1)["stats"]["incoming_messages"], 1)
        self.assertEqual(len(self._memories(1)), 1)
        self.assertEqual(
            inbound_manager.get_record(1, 302)["state"],
            "completed"
        )

    async def test_committed_effect_without_ledger_is_reconciled_on_retry(self):

        text = "hello"
        self._enqueue(1, 303, text)
        record_id = inbound_manager.make_record_id(1, 303)

        # Simulate the cancellation window: the durable profile write,
        # including its event key, completed before the inbound ledger update.
        user_profiles.record_incoming_message(
            1,
            "Test",
            None,
            event_key=record_id
        )

        self.assertEqual(
            self._profile(1)["stats"]["incoming_messages"],
            1
        )
        self.assertNotIn(
            "profile_record",
            inbound_manager.get_record(1, 303)["effects"]
        )

        await self._process(1, 303, text)

        self.assertEqual(
            self._profile(1)["stats"]["incoming_messages"],
            1
        )
        self.assertIn(
            "profile_record",
            inbound_manager.get_record(1, 303)["effects"]
        )
        self.assertEqual(
            inbound_manager.get_record(1, 303)["state"],
            "completed"
        )


class LeaseSafetyTests(_ReliabilityCase):

    async def test_lease_loss_after_queue_write_blocks_auto_reply(self):

        self._enqueue(1, 351, "hello")
        client = SimpleNamespace(send_message=AsyncMock())
        original_guard = main._raise_if_processing_aborted
        observed = {"lost": False}

        def guard_after_queue(lease_state):

            if reply_manager.load_replies() and not observed["lost"]:
                observed["lost"] = True
                lease_state["lost"] = True

            original_guard(lease_state)

        with patch.object(main, "AUTO_REPLY", True), patch.object(
            main,
            "_raise_if_processing_aborted",
            side_effect=guard_after_queue
        ):
            with self.assertRaises(inbound_manager.InboundLeaseError):
                await main.process_message_batch(
                    client,
                    [Event(1, 351, "hello")]
                )

        client.send_message.assert_not_awaited()
        replies = reply_manager.load_replies()
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0]["status"], "pending")
        self.assertEqual(
            inbound_manager.get_record(1, 351)["state"],
            "processing"
        )


class SingleInstanceTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.lock_path = Path(self.temp.name) / ".bot.lock"

    def test_contention_release_and_reacquisition(self):

        first = instance_lock.SingleInstanceLock(self.lock_path)
        second = instance_lock.SingleInstanceLock(self.lock_path)
        third = instance_lock.SingleInstanceLock(self.lock_path)

        first.acquire()
        try:
            with self.assertRaises(instance_lock.SingleInstanceError):
                second.acquire()
        finally:
            first.release()

        third.acquire()
        third.release()

    def test_lock_is_released_when_process_terminates(self):

        code = (
            "import sys\n"
            "from instance_lock import SingleInstanceLock\n"
            "lock = SingleInstanceLock(sys.argv[1])\n"
            "lock.acquire()\n"
            "print('locked', flush=True)\n"
            "input()\n"
        )

        process = subprocess.Popen(
            [sys.executable, "-c", code, str(self.lock_path)],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

        try:
            line = process.stdout.readline().strip()
            self.assertEqual(line, "locked")

            contender = instance_lock.SingleInstanceLock(self.lock_path)
            with self.assertRaises(instance_lock.SingleInstanceError):
                contender.acquire()

            process.terminate()
            process.wait(timeout=10)

            last_error = None

            for _ in range(100):

                reacquired = instance_lock.SingleInstanceLock(self.lock_path)

                try:
                    reacquired.acquire()
                    reacquired.release()
                    last_error = None
                    break
                except instance_lock.SingleInstanceError as error:
                    last_error = error
                    time.sleep(0.05)

            if last_error is not None:
                raise last_error
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
            process.stdin.close()
            process.stdout.close()
            process.stderr.close()


class StartupLockTests(_ReliabilityCase):

    async def test_second_instance_fails_before_runtime_state_reads(self):

        held = instance_lock.SingleInstanceLock(main.INSTANCE_LOCK_PATH)
        held.acquire()

        try:
            with patch.object(main, "load_replies") as load_replies:
                with self.assertRaises(instance_lock.SingleInstanceError):
                    await main.main()

                load_replies.assert_not_called()
        finally:
            held.release()

    async def test_startup_failure_releases_the_lock(self):

        with patch.object(main, "validate_config"), patch.object(
            main,
            "load_replies",
            side_effect=reply_manager.QueueCorruptError("broken")
        ):
            with self.assertRaises(main.StartupStorageError):
                await main.main()

        reacquired = instance_lock.SingleInstanceLock(main.INSTANCE_LOCK_PATH)
        reacquired.acquire()
        reacquired.release()


if __name__ == "__main__":

    unittest.main()
