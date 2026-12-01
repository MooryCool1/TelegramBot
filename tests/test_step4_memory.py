
import json
import tempfile
import unittest

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ai_engine
import learning_engine
import memory
import user_profiles


class StorageTestCase(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.chat = 900001

        patchers = (
            patch.object(memory, "USERS_DIR", self.root / "users"),
            patch.object(
                learning_engine,
                "DATA_DIR",
                self.root / "learning"
            ),
            patch.object(
                learning_engine,
                "USERS_DIR",
                self.root / "learning" / "users"
            ),
            patch.object(
                learning_engine,
                "LEGACY_FILE",
                self.root / "learning" / "learned_preferences.json"
            ),
            patch.object(
                user_profiles,
                "DATA_DIR",
                str(self.root / "users")
            )
        )

        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)


class MemoryStep4Tests(StorageTestCase):

    def _write_json(self, path, payload):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8"
        )

    def test_legacy_memory_migrates_without_losing_unknown_fields(self):
        path = memory.get_memory_file(self.chat)

        self._write_json(path, {
            "chat_id": str(self.chat),
            "unknown_top": "keep-me",
            "memories": [
                {
                    "id": "legacy-one",
                    "category": "personal_fact",
                    "content": "I work with Django",
                    "source": "explicit",
                    "unknown_item": "keep-item"
                }
            ]
        })

        data = memory.load_memory(self.chat)

        self.assertEqual(data["version"], 2)
        self.assertEqual(data["unknown_top"], "keep-me")
        self.assertEqual(data["memories"][0]["unknown_item"], "keep-item")
        self.assertEqual(data["memories"][0]["status"], "active")
        self.assertIn("importance", data["memories"][0])
        self.assertIn("confidence", data["memories"][0])

        self.assertTrue(memory.migrate_memory(self.chat))

        raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(raw["version"], 2)
        self.assertEqual(raw["unknown_top"], "keep-me")
        self.assertEqual(raw["memories"][0]["unknown_item"], "keep-item")

    def test_extracts_supported_categories_but_not_ordinary_chat(self):
        cases = (
            ("Remember that I have a sister.", "personal_fact"),
            ("Remember that I prefer short answers.", "communication_preference"),
            ("I enjoy hiking.", "interest"),
            ("I plan to visit Japan.", "plan_goal"),
            ("My birthday is May 5.", "important_event"),
            ("Call me Alex.", "preferred_name"),
            ("I live in Paris.", "personal_fact")
        )

        for message, expected_category in cases:
            with self.subTest(message=message):
                self.assertTrue(
                    memory.learn_explicit_memory(self.chat, message)
                )

                matching = [
                    item for item in memory.load_memory(self.chat)["memories"]
                    if item["category"] == expected_category
                ]
                self.assertTrue(matching)

        self.assertFalse(
            memory.learn_explicit_memory(
                self.chat,
                "hello, how are you today?"
            )
        )
        self.assertFalse(
            memory.learn_explicit_memory(
                self.chat,
                "I'm a bit tired."
            )
        )

    def test_scores_evidence_and_timestamps_are_stored(self):
        self.assertTrue(memory.add_memory(
            self.chat,
            "personal_fact",
            "I work with Django",
            subject="work_stack"
        ))

        item = memory.load_memory(self.chat)["memories"][0]

        self.assertGreater(item["importance"], 0.0)
        self.assertLessEqual(item["importance"], 1.0)
        self.assertGreaterEqual(item["confidence"], 0.8)
        self.assertTrue(item["evidence"])
        self.assertEqual(item["created_at"], item["updated_at"])
        self.assertIsNone(item["last_relevant_at"])

    def test_relevance_filters_unrelated_memories_and_marks_used_ones(self):
        memory.add_memory(
            self.chat, "personal_fact", "I work with Django",
            subject="work_stack"
        )
        memory.add_memory(
            self.chat, "preference", "My favorite food is pizza",
            subject="favorite_food"
        )
        memory.add_memory(
            self.chat, "interest", "I enjoy jazz music"
        )
        memory.add_memory(
            self.chat, "preferred_name", "Alex"
        )
        memory.add_memory(
            self.chat, "communication_preference",
            "I prefer no emojis",
            subject="emoji_usage"
        )

        context = memory.format_memory_context(
            self.chat,
            query="What did I say about my Django programming project?"
        )

        self.assertIn("I work with Django", context)
        self.assertNotIn("My favorite food is pizza", context)
        self.assertNotIn("I enjoy jazz music", context)

        retrieved = memory.retrieve_relevant_memories(
            self.chat,
            "What did I say about my Django programming project?"
        )
        contents = [item["content"] for item in retrieved]

        self.assertIn("I work with Django", contents)
        self.assertNotIn("My favorite food is pizza", contents)
        self.assertNotIn("I enjoy jazz music", contents)

        food_context = memory.format_memory_context(
            self.chat,
            query="What is my favorite food?"
        )
        self.assertIn("pizza", food_context)
        self.assertNotIn("I work with Django", food_context)

        name_context = memory.format_memory_context(
            self.chat,
            query="What is my name?"
        )
        self.assertIn("Alex", name_context)

        reloaded = memory.load_memory(self.chat)["memories"]
        used = [
            item for item in reloaded
            if item["content"] == "I work with Django"
        ][0]
        self.assertIsNotNone(used["last_relevant_at"])

    def test_corrections_supersede_without_deleting_history(self):
        memory.add_memory(
            self.chat, "personal_fact", "I work with Django",
            subject="work_stack"
        )

        self.assertTrue(memory.learn_explicit_memory(
            self.chat,
            "Actually, I switched from Django to FastAPI."
        ))

        items = memory.load_memory(self.chat)["memories"]
        old = [item for item in items if item["content"] == "I work with Django"][0]
        new = [item for item in items if "FastAPI" in item["content"]][0]

        self.assertEqual(old["status"], "superseded")
        self.assertEqual(old["superseded_by"], new["id"])
        self.assertEqual(new["status"], "active")

        context = memory.format_memory_context(
            self.chat,
            query="What is my programming stack?"
        )
        self.assertNotIn("I work with Django", context)
        self.assertIn("FastAPI", context)

        memory.add_memory(
            self.chat, "preferred_name", "Ali"
        )
        self.assertTrue(memory.learn_explicit_memory(
            self.chat,
            "Actually, call me Alex."
        ))

        names = [
            item for item in memory.load_memory(self.chat)["memories"]
            if item["category"] == "preferred_name"
        ]
        self.assertEqual(len(names), 2)
        self.assertTrue(any(
            item["content"] == "Ali" and item["status"] == "superseded"
            for item in names
        ))
        self.assertTrue(any(
            item["content"] == "Alex" and item["status"] == "active"
            for item in names
        ))

    def test_sensitive_information_is_not_stored(self):
        messages = (
            "Remember my password is hunter2",
            "My card number is 4111 1111 1111 1111",
            "I am a Muslim",
            "I am 34 years old",
            "My religion is Islam",
            "My API key is sk-abcdefgh12345678"
        )

        for message in messages:
            with self.subTest(message=message):
                self.assertFalse(
                    memory.learn_explicit_memory(self.chat, message)
                )

        self.assertEqual(
            memory.load_memory(self.chat)["memories"],
            []
        )

        self.assertTrue(memory.learn_explicit_memory(
            self.chat,
            "I work with Django."
        ))

    def test_uncertain_remember_is_labeled_uncertain(self):
        self.assertTrue(memory.learn_explicit_memory(
            self.chat,
            "Remember that maybe I will move to Berlin."
        ))

        item = memory.load_memory(self.chat)["memories"][0]

        self.assertEqual(item["source"], "uncertain")
        self.assertLessEqual(item["confidence"], 0.6)
        self.assertEqual(item["category"], "plan_goal")

        context = memory.format_memory_context(
            self.chat,
            query="Berlin move"
        )
        self.assertIn("نامطمئن", context)

    def test_corrupt_memory_is_backed_up_before_recovery(self):
        path = memory.get_memory_file(self.chat)
        path.write_text("{not valid json", encoding="utf-8")

        self.assertEqual(
            memory.load_memory(self.chat)["memories"],
            []
        )

        backups = list(path.parent.glob("memory.corrupt.*.json"))
        self.assertEqual(len(backups), 1)
        self.assertIn("{not valid json", backups[0].read_text(encoding="utf-8"))

        self.assertTrue(memory.add_memory(
            self.chat,
            "personal_fact",
            "I work with Django"
        ))

        raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(raw["version"], 2)
        self.assertEqual(len(raw["memories"]), 1)

    def test_memory_is_isolated_per_chat_and_concurrent_adds_are_safe(self):
        memory.add_memory(1, "personal_fact", "I work with Django")
        memory.add_memory(2, "personal_fact", "I work with FastAPI")

        context_one = memory.format_memory_context(
            1, query="programming project"
        )
        context_two = memory.format_memory_context(
            2, query="programming project"
        )

        self.assertIn("Django", context_one)
        self.assertNotIn("FastAPI", context_one)
        self.assertIn("FastAPI", context_two)
        self.assertNotIn("Django", context_two)

        def add(index):
            return memory.add_memory(
                self.chat,
                "interest",
                f"I enjoy hobby number {index}"
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(add, range(12)))

        self.assertTrue(all(results))
        active = [
            item for item in memory.load_memory(self.chat)["memories"]
            if item["status"] == "active"
        ]
        self.assertEqual(len(active), 12)


    def test_event_language_possession_and_selective_retrieval(self):
        cases = (
            ("Remember that I have an exam on Friday.", "important_event"),
            ("Remember that I prefer replies in English.", "communication_preference"),
            ("I have a sister.", "personal_fact"),
            ("I study medicine.", "personal_fact"),
            ("I am from Iran.", "personal_fact")
        )

        for message, category in cases:
            with self.subTest(message=message):
                self.assertTrue(memory.learn_explicit_memory(self.chat, message))

                matching = [
                    item for item in memory.load_memory(self.chat)["memories"]
                    if item["category"] == category
                ]
                self.assertTrue(matching)

        origin_context = memory.format_memory_context(
            self.chat,
            query="Where am I from?"
        )
        self.assertIn("Iran", origin_context)
        self.assertNotIn("sister", origin_context)
        self.assertNotIn("medicine", origin_context)

        sibling_context = memory.format_memory_context(
            self.chat,
            query="Do I have siblings?"
        )
        self.assertIn("sister", sibling_context)
        self.assertNotIn("medicine", sibling_context)

        exam_context = memory.format_memory_context(
            self.chat,
            query="What exam do I have?"
        )
        self.assertIn("exam", exam_context)

    def test_plan_correction_keeps_history_and_uses_new_plan(self):
        self.assertTrue(memory.learn_explicit_memory(
            self.chat,
            "I plan to visit Japan."
        ))
        self.assertTrue(memory.learn_explicit_memory(
            self.chat,
            "Actually, I plan to visit Italy."
        ))

        plans = [
            item for item in memory.load_memory(self.chat)["memories"]
            if item["category"] == "plan_goal"
        ]

        self.assertTrue(any(
            "Japan" in item["content"] and item["status"] == "superseded"
            for item in plans
        ))
        self.assertTrue(any(
            "Italy" in item["content"] and item["status"] == "active"
            for item in plans
        ))

        context = memory.format_memory_context(
            self.chat,
            query="What are my plans?"
        )
        self.assertIn("Italy", context)
        self.assertNotIn("Japan", context)

    def test_sensitive_evidence_and_logs_do_not_leak_values(self):
        with patch("builtins.print") as log:
            self.assertFalse(memory.add_memory(
                self.chat,
                "preference",
                "I prefer tea",
                evidence="my password is hunter2"
            ))
            self.assertFalse(memory.learn_explicit_memory(
                self.chat,
                "Remember my card number is 4111 1111 1111 1111"
            ))

        output = " ".join(str(call) for call in log.call_args_list)
        self.assertNotIn("hunter2", output)
        self.assertNotIn("4111", output)
        self.assertEqual(memory.load_memory(self.chat)["memories"], [])


class LearningStep4Tests(StorageTestCase):

    def test_global_legacy_dict_is_read_and_upgraded(self):
        path = Path(learning_engine.LEGACY_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "version": 1,
            "preferences": [
                {
                    "id": "legacy-global",
                    "instruction": "Be warm",
                    "category": "affection",
                    "confidence": 0.8,
                    "evidence_count": 2
                }
            ],
            "updated_at": "2026-01-01T00:00:00"
        }), encoding="utf-8")

        loaded = learning_engine.load_learned_preferences()

        self.assertEqual(loaded[0]["content"], "Be warm")
        self.assertEqual(loaded[0]["kind"], "explicit")
        self.assertEqual(loaded[0]["confidence"], 0.8)
        self.assertEqual(loaded[0]["evidence_count"], 2)

        self.assertTrue(learning_engine.add_learned_preference(
            None, "tone", "Be formal"
        ))

        raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertIsInstance(raw, dict)
        self.assertEqual(raw["version"], 2)
        self.assertEqual(len(raw["preferences"]), 2)
        self.assertEqual(
            raw["preferences"][0]["instruction"],
            "Be warm"
        )

    def test_legacy_per_chat_behavior_is_labeled(self):
        path = learning_engine._learning_file(self.chat)
        path.write_text(json.dumps([
            {
                "category": "humor",
                "content": "مخاطب شوخی را دوست دارد.",
                "source": "behavior_observation"
            }
        ], ensure_ascii=False), encoding="utf-8")

        loaded = learning_engine.load_learned_preferences(self.chat)
        self.assertEqual(loaded[0]["kind"], "behavioral")

        formatted = learning_engine.format_preferences_context(
            chat_id=self.chat
        )
        self.assertIn("رفتاری", formatted)

    def test_explicit_preference_beats_behavior_and_supersedes_history(self):
        learning_engine.add_learned_preference(
            self.chat, "tone", "Be formal"
        )

        self.assertFalse(learning_engine.add_learned_preference(
            self.chat,
            "tone",
            "Be casual",
            source="behavior_observation",
            kind="behavioral"
        ))

        learning_engine.add_learned_preference(
            self.chat, "message_length", "Short answers"
        )
        learning_engine.add_learned_preference(
            self.chat, "message_length", "Detailed answers"
        )

        prefs = learning_engine.load_learned_preferences(self.chat)

        self.assertEqual(len(prefs), 3)
        length = [
            item for item in prefs
            if item["category"] == "message_length"
        ]
        self.assertTrue(any(
            item["content"] == "Short answers"
            and item["status"] == "superseded"
            for item in length
        ))
        self.assertTrue(any(
            item["content"] == "Detailed answers"
            and item["status"] == "active"
            for item in length
        ))

        formatted = learning_engine.format_preferences_context(
            chat_id=self.chat
        )
        self.assertIn("Be formal", formatted)
        self.assertIn("Detailed answers", formatted)
        self.assertNotIn("Be casual", formatted)
        self.assertNotIn("Short answers", formatted)

    def test_temporary_preference_expires(self):
        learning_engine.add_learned_preference(
            self.chat,
            "message_length",
            "Short answers",
            temporary=True
        )

        item = learning_engine.load_learned_preferences(self.chat)[0]
        self.assertEqual(item["kind"], "temporary")
        self.assertTrue(item["expires_at"])
        self.assertIn(
            "موقت",
            learning_engine.format_preferences_context(
                chat_id=self.chat
            )
        )

        item["expires_at"] = (
            datetime.now() - timedelta(hours=1)
        ).isoformat(timespec="seconds")

        learning_engine.save_learned_preferences([item], self.chat)

        refreshed = learning_engine.load_learned_preferences(self.chat)[0]
        self.assertFalse(
            learning_engine.preference_is_active(refreshed)
        )
        self.assertNotIn(
            "Short answers",
            learning_engine.format_preferences_context(
                chat_id=self.chat
            )
        )

    def test_uncertain_preference_is_not_confirmed_and_explicit_wins(self):
        learning_engine.add_learned_preference(
            self.chat,
            "tone",
            "Maybe casual",
            kind="uncertain",
            source="uncertain",
            confidence=0.5
        )

        formatted = learning_engine.format_preferences_context(
            chat_id=self.chat
        )
        self.assertIn("نامطمئن", formatted)

        learning_engine.add_learned_preference(
            self.chat,
            "tone",
            "Definitely formal"
        )

        prefs = learning_engine.load_learned_preferences(self.chat)
        uncertain = [
            item for item in prefs
            if item["content"] == "Maybe casual"
        ][0]
        self.assertEqual(uncertain["status"], "superseded")

        formatted = learning_engine.format_preferences_context(
            chat_id=self.chat
        )
        self.assertIn("Definitely formal", formatted)
        self.assertNotIn("Maybe casual", formatted)

    def test_behavioral_threshold_records_confidence_and_evidence(self):
        for index in range(3):
            history = [
                {"sender": "partner", "text": "جوک بگو"},
                {
                    "sender": "me",
                    "text": "یک جوک",
                    "message_id": 100 + index
                }
            ]

            learning_engine.learn_from_behavior(
                "😂",
                history,
                self.chat
            )

        prefs = learning_engine.load_learned_preferences(self.chat)
        humor = [
            item for item in prefs
            if item["category"] == "humor"
        ][0]

        self.assertEqual(humor["kind"], "behavioral")
        self.assertEqual(humor["evidence_count"], 3)
        self.assertGreater(humor["confidence"], 0.6)
        self.assertIn("رفتاری", learning_engine.format_preferences_context(
            chat_id=self.chat
        ))

    def test_english_explicit_temporary_and_uncertain_messages(self):
        explicit_chat = 910001
        temporary_chat = 910002
        uncertain_chat = 910003

        self.assertTrue(learning_engine.learn_from_message(
            "I don't like emojis.",
            [],
            explicit_chat
        ))
        self.assertTrue(learning_engine.learn_from_message(
            "This time keep it short.",
            [],
            temporary_chat
        ))
        self.assertTrue(learning_engine.learn_from_message(
            "Maybe keep it short.",
            [],
            uncertain_chat
        ))

        explicit = learning_engine.load_learned_preferences(explicit_chat)[0]
        temporary = learning_engine.load_learned_preferences(temporary_chat)[0]
        uncertain = learning_engine.load_learned_preferences(uncertain_chat)[0]

        self.assertEqual(explicit["kind"], "explicit")
        self.assertEqual(explicit["category"], "emoji_usage")
        self.assertEqual(temporary["kind"], "temporary")
        self.assertTrue(temporary["expires_at"])
        self.assertEqual(uncertain["kind"], "uncertain")
        self.assertLessEqual(uncertain["confidence"], 0.6)

    def test_corrupt_preferences_are_backed_up(self):
        path = learning_engine._learning_file(self.chat)
        path.write_text("not-json", encoding="utf-8")

        self.assertEqual(
            learning_engine.load_learned_preferences(self.chat),
            []
        )

        backups = list(path.parent.glob("learned_preferences.corrupt.*.json"))
        self.assertEqual(len(backups), 1)

        self.assertTrue(learning_engine.add_learned_preference(
            self.chat,
            "tone",
            "Be formal"
        ))

        raw = json.loads(path.read_text(encoding="utf-8"))
        self.assertIsInstance(raw, list)
        self.assertEqual(raw[0]["content"], "Be formal")


    def test_per_chat_preference_dict_metadata_is_preserved(self):
        path = learning_engine._learning_file(self.chat)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            json.dump({
                "version": 1,
                "custom_metadata": "keep-me",
                "preferences": [{
                    "category": "tone",
                    "content": "legacy formal tone",
                    "source": "explicit"
                }]
            }, file, ensure_ascii=False)

        self.assertTrue(learning_engine.add_learned_preference(
            self.chat,
            "emoji_usage",
            "مخاطب ایموجی را ترجیح می‌دهد."
        ))

        with open(path, "r", encoding="utf-8") as file:
            raw = json.load(file)

        self.assertIsInstance(raw, dict)
        self.assertEqual(raw["custom_metadata"], "keep-me")
        self.assertEqual(raw["version"], 2)
        self.assertEqual(len(raw["preferences"]), 2)

    def test_negative_humor_is_not_learned_as_positive(self):
        self.assertTrue(learning_engine.learn_from_message(
            "I don't like jokes.",
            [],
            self.chat
        ))

        active = learning_engine.load_active_preferences(self.chat)

        self.assertEqual(len(active), 1)
        self.assertIn("نمی‌پسندد", active[0]["content"])
        self.assertNotIn("دوست دارد", active[0]["content"])

    def test_card_secrets_are_rejected_in_content_and_evidence(self):
        with patch("builtins.print") as log:
            self.assertFalse(learning_engine.add_learned_preference(
                self.chat,
                "communication",
                "my card number is 4111 1111 1111 1111"
            ))
            self.assertFalse(learning_engine.add_learned_preference(
                self.chat,
                "communication",
                "مخاطب پاسخ کوتاه را ترجیح می‌دهد.",
                evidence="4111 1111 1111 1111"
            ))

        output = " ".join(str(call) for call in log.call_args_list)
        self.assertNotIn("4111", output)
        self.assertEqual(
            learning_engine.load_active_preferences(self.chat),
            []
        )

    def test_explicit_duplicate_upgrades_temporary_preference(self):
        self.assertTrue(learning_engine.add_learned_preference(
            self.chat,
            "message_length",
            "مخاطب پاسخ کوتاه را ترجیح می‌دهد.",
            kind="temporary",
            temporary=True
        ))
        self.assertTrue(learning_engine.add_learned_preference(
            self.chat,
            "message_length",
            "مخاطب پاسخ کوتاه را ترجیح می‌دهد.",
            kind="explicit"
        ))

        active = learning_engine.load_active_preferences(self.chat)

        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["kind"], "explicit")
        self.assertIsNone(active[0]["expires_at"])

    def test_timezone_aware_expiry_is_compared_safely(self):
        self.assertTrue(learning_engine.add_learned_preference(
            self.chat,
            "tone",
            "مخاطب لحن رسمی را ترجیح می‌دهد.",
            kind="temporary",
            temporary=True
        ))

        preferences = learning_engine.load_learned_preferences(self.chat)
        preferences[0]["expires_at"] = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        ).isoformat()

        self.assertTrue(learning_engine.save_learned_preferences(
            preferences,
            self.chat
        ))
        self.assertEqual(
            learning_engine.load_active_preferences(self.chat),
            []
        )


class ProfileStep4Tests(StorageTestCase):

    def setUp(self):
        super().setUp()

        patchers = (
            patch.object(user_profiles, "GROQ_API_KEY", "test-key"),
            patch.object(user_profiles, "GROQ_MODEL", "test-model")
        )

        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

        self.chat = 920001

    def _response(self, payload):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(payload)
                    )
                )
            ]
        )

    def _analyze(self, payload, history, incoming):
        with patch.object(
            user_profiles,
            "create_chat_completion",
            return_value=self._response(payload)
        ):
            return user_profiles.analyze_user_profile(
                self.chat,
                history=history,
                incoming_message=incoming
            )

    def _payload(self, **overrides):
        payload = {
            "language": "fa",
            "communication_style": "casual",
            "message_length": "short",
            "emoji_usage": "rare",
            "relationship_type": "unknown",
            "relationship_confidence": 0.0,
            "relationship_evidence": "",
            "preferred_name": "",
            "preferred_name_confidence": 0.0,
            "preferred_name_evidence": "",
            "profile_summary": "",
            "profile_summary_confidence": 0.0
        }
        payload.update(overrides)
        return payload

    def test_legacy_profile_migrates_and_preserves_custom_fields(self):
        path = Path(user_profiles._profile_path(self.chat))
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(json.dumps({
            "version": 1,
            "chat_id": str(self.chat),
            "telegram": {"display_name": "Test", "username": "test"},
            "stats": {
                "incoming_messages": 4,
                "last_analyzed_count": 3
            },
            "profile": {
                "language": "fa",
                "communication_style": "casual",
                "message_length": "short",
                "emoji_usage": "rare",
                "relationship_type": "unknown",
                "relationship_confidence": 0.0,
                "relationship_evidence": "",
                "preferred_name": "Ali",
                "preferred_name_evidence": "call me Ali",
                "profile_summary": "Old summary"
            },
            "custom_top": "keep",
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00"
        }), encoding="utf-8")

        loaded = user_profiles.load_user_profile(self.chat)

        self.assertEqual(loaded["version"], 2)
        self.assertEqual(loaded["custom_top"], "keep")
        self.assertEqual(loaded["profile"]["preferred_name"], "Ali")
        self.assertGreaterEqual(
            loaded["profile"]["preferred_name_confidence"],
            0.7
        )
        self.assertEqual(loaded["preferred_name_history"], [])

    def test_corrupt_profile_is_backed_up(self):
        path = Path(user_profiles._profile_path(self.chat))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{bad profile", encoding="utf-8")

        self.assertIsNone(user_profiles.load_user_profile(self.chat))

        backups = list(path.parent.glob("profile.corrupt.*.json"))
        self.assertEqual(len(backups), 1)
        self.assertIn("{bad profile", backups[0].read_text(encoding="utf-8"))

    def test_preferred_name_requires_cue_and_confidence_and_keeps_history(self):
        user_profiles.get_or_create_user_profile(self.chat)

        self.assertTrue(self._analyze(
            self._payload(
                preferred_name="Ali",
                preferred_name_confidence=0.95,
                preferred_name_evidence="Ali"
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "Ali"
        ))
        self.assertEqual(
            user_profiles.load_user_profile(self.chat)["profile"]["preferred_name"],
            ""
        )

        self.assertTrue(self._analyze(
            self._payload(
                preferred_name="Ali",
                preferred_name_confidence=0.9,
                preferred_name_evidence="call me Ali"
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "call me Ali"
        ))
        self.assertEqual(
            user_profiles.load_user_profile(self.chat)["profile"]["preferred_name"],
            "Ali"
        )

        self.assertTrue(self._analyze(
            self._payload(
                preferred_name="Alex",
                preferred_name_confidence=0.5,
                preferred_name_evidence="call me Alex"
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "call me Alex"
        ))
        self.assertEqual(
            user_profiles.load_user_profile(self.chat)["profile"]["preferred_name"],
            "Ali"
        )

        self.assertTrue(self._analyze(
            self._payload(
                preferred_name="Alex",
                preferred_name_confidence=0.95,
                preferred_name_evidence="call me Alex"
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "call me Alex"
        ))

        loaded = user_profiles.load_user_profile(self.chat)
        self.assertEqual(loaded["profile"]["preferred_name"], "Alex")
        self.assertEqual(
            loaded["preferred_name_history"][-1]["previous_name"],
            "Ali"
        )
        self.assertEqual(
            loaded["preferred_name_history"][-1]["new_name"],
            "Alex"
        )

    def test_relationship_requires_evidence_and_does_not_downgrade(self):
        user_profiles.get_or_create_user_profile(self.chat)

        self.assertTrue(self._analyze(
            self._payload(
                relationship_type="friend",
                relationship_confidence=0.9,
                relationship_evidence="my friend"
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "my friend"
        ))
        self.assertEqual(
            user_profiles.load_user_profile(self.chat)["profile"]["relationship_type"],
            "friend"
        )

        self.assertTrue(self._analyze(
            self._payload(),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "my friend"
        ))
        self.assertEqual(
            user_profiles.load_user_profile(self.chat)["profile"]["relationship_type"],
            "friend"
        )

        self.assertTrue(self._analyze(
            self._payload(
                relationship_type="romantic_partner",
                relationship_confidence=0.5,
                relationship_evidence="my partner"
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "my partner"
        ))
        self.assertEqual(
            user_profiles.load_user_profile(self.chat)["profile"]["relationship_type"],
            "friend"
        )

        self.assertTrue(self._analyze(
            self._payload(
                relationship_type="romantic_partner",
                relationship_confidence=0.95,
                relationship_evidence="my partner"
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "my partner"
        ))

        loaded = user_profiles.load_user_profile(self.chat)
        self.assertEqual(
            loaded["profile"]["relationship_type"],
            "romantic_partner"
        )
        self.assertEqual(
            loaded["relationship_history"][-1]["previous_type"],
            "friend"
        )

    def test_summary_requires_enough_samples_and_is_bounded(self):
        user_profiles.get_or_create_user_profile(self.chat)

        self.assertTrue(self._analyze(
            self._payload(
                profile_summary="One. Two. Three.",
                profile_summary_confidence=0.9
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"}
            ],
            "fine"
        ))
        self.assertEqual(
            user_profiles.load_user_profile(self.chat)["profile"]["profile_summary"],
            ""
        )

        self.assertTrue(self._analyze(
            self._payload(
                profile_summary="One. Two. Three.",
                profile_summary_confidence=0.9
            ),
            [
                {"sender": "partner", "text": "hello"},
                {"sender": "partner", "text": "how are you"},
                {"sender": "partner", "text": "fine"},
                {"sender": "partner", "text": "thanks"}
            ],
            "good"
        ))

        profile = user_profiles.load_user_profile(self.chat)["profile"]
        self.assertEqual(profile["profile_summary"], "One. Two.")
        self.assertGreaterEqual(profile["sample_count"], 5)


class AIStep4Tests(unittest.TestCase):

    def test_recipient_context_filters_low_confidence_data(self):
        compact = ai_engine._compact_recipient_profile({
            "profile": {
                "language": "fa",
                "communication_style": "casual",
                "relationship_type": "romantic_partner",
                "relationship_confidence": 0.4,
                "relationship_evidence": "my love",
                "preferred_name": "Ali",
                "preferred_name_confidence": 0.3,
                "profile_summary": "A very confident summary.",
                "profile_summary_confidence": 0.4
            }
        })

        self.assertEqual(compact["language"], "fa")
        self.assertEqual(compact["relationship_type"], "unknown")
        self.assertNotIn("preferred_name", compact)
        self.assertNotIn("profile_summary", compact)
        self.assertNotIn("relationship_evidence", compact)

    def test_recipient_context_keeps_high_confidence_data(self):
        compact = ai_engine._compact_recipient_profile({
            "profile": {
                "relationship_type": "friend",
                "relationship_confidence": 0.9,
                "relationship_evidence": "my friend",
                "preferred_name": "Ali",
                "preferred_name_confidence": 0.9,
                "preferred_name_evidence": "call me Ali",
                "profile_summary": "Speaks casually.",
                "profile_summary_confidence": 0.7
            }
        })

        self.assertEqual(compact["relationship_type"], "friend")
        self.assertEqual(compact["preferred_name"], "Ali")
        self.assertEqual(compact["profile_summary"], "Speaks casually.")

    def test_preference_compaction_obeys_priority_and_expiry(self):
        past = (
            datetime.now() - timedelta(hours=1)
        ).isoformat(timespec="seconds")

        compact = ai_engine._compact_preferences([
            {
                "category": "tone",
                "content": "explicit formal",
                "kind": "explicit",
                "confidence": 0.9
            },
            {
                "category": "tone",
                "content": "behavior casual",
                "kind": "behavioral",
                "confidence": 0.6
            },
            {
                "category": "emoji_usage",
                "content": "superseded emoji",
                "kind": "explicit",
                "status": "superseded"
            },
            {
                "category": "message_length",
                "content": "expired short",
                "kind": "explicit",
                "expires_at": past
            }
        ])

        contents = [item["content"] for item in compact]
        self.assertIn("explicit formal", contents)
        self.assertNotIn("behavior casual", contents)
        self.assertNotIn("superseded emoji", contents)
        self.assertNotIn("expired short", contents)

    def test_prompt_contains_memory_and_behavioral_guidance(self):
        prompt = ai_engine.build_system_prompt(
            {"tone": "casual"},
            [
                {
                    "category": "tone",
                    "content": "casual",
                    "kind": "behavioral",
                    "confidence": 0.6
                }
            ],
            {"profile": {"relationship_type": "unknown"}},
            "I work with Django"
        )

        self.assertIn("I work with Django", prompt)
        self.assertIn("casual", prompt)
        self.assertIn("behavioral", prompt)
        self.assertIn("ترجیح صریح", prompt)


if __name__ == "__main__":
    unittest.main()
