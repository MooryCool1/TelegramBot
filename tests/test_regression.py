"""Offline regression tests. No Telegram or Groq network access is used."""
import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import ai_engine
import analyzer
import groq_manager
import main
import memory
import reply_manager
import user_profiles


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.patches = [
            patch.object(memory, 'USERS_DIR', root / 'users'),
            patch.object(user_profiles, 'DATA_DIR', str(root / 'users')),
            patch.object(reply_manager, 'DATA_DIR', str(root)),
            patch.object(reply_manager, 'DATA_FILE', str(root / 'queue.json')),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(self.temp.cleanup)
        for p in self.patches:
            self.addCleanup(p.stop)

    def test_memory_isolation_and_existing_format(self):
        memory.add_memory(1, 'interest', 'cycling')
        memory.add_memory(2, 'interest', 'reading')
        self.assertEqual(memory.load_memory(1)['memories'][0]['content'], 'cycling')
        self.assertEqual(memory.load_memory(2)['memories'][0]['content'], 'reading')
        self.assertEqual(json.loads(memory.get_memory_file(1).read_text(encoding='utf-8'))['chat_id'], '1')

    def test_profile_isolation_and_existing_format(self):
        user_profiles.record_incoming_message(1, 'Alice')
        user_profiles.record_incoming_message(2, 'Bob')
        user_profiles.record_incoming_message(1, 'Alice')
        self.assertEqual(user_profiles.load_user_profile(1)['stats']['incoming_messages'], 2)
        self.assertEqual(user_profiles.load_user_profile(2)['telegram']['display_name'], 'Bob')
        self.assertEqual(user_profiles.load_user_profile(2)['stats']['incoming_messages'], 1)

    def test_duplicate_ids_are_scoped_to_chat(self):
        self.assertIsNotNone(reply_manager.add_suggestion('a', 'b', chat_id=1, message_ids=[10, 11]))
        self.assertIsNone(reply_manager.add_suggestion('a', 'b', chat_id=1, message_id=11))
        self.assertIsNotNone(reply_manager.add_suggestion('a', 'b', chat_id=2, message_id=11))

    def test_legacy_queue_message_id_is_deduplicated(self):
        Path(reply_manager.DATA_FILE).write_text(json.dumps([{'chat_id': 1, 'message_id': 42, 'status': 'sent'}]), encoding='utf-8')
        self.assertIsNone(reply_manager.add_suggestion('a', 'b', chat_id=1, message_id=42))
        self.assertIsNotNone(reply_manager.add_suggestion('a', 'b', chat_id=2, message_id=42))

    def test_concurrent_queue_duplicate_has_one_winner(self):
        def add(_):
            return reply_manager.add_suggestion('a', 'b', chat_id=1, message_id=42)
        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(add, range(16)))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(len(reply_manager.load_replies()), 1)

    def test_groq_failure_returns_none(self):
        with patch.object(ai_engine, 'load_profile', return_value={}), patch.object(ai_engine, 'create_chat_completion', side_effect=RuntimeError('offline')):
            self.assertIsNone(ai_engine.generate_reply('hello'))

    def test_simultaneous_claims_have_one_winner(self):
        def claim(_):
            return reply_manager.claim_messages(1, [900])

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(claim, range(16)))

        winners = [result for result in results if result]
        self.assertEqual(len(winners), 1)
        self.assertEqual(len(reply_manager._load_claims()), 1)
        self.assertTrue(reply_manager.release_claim(winners[0]))
        self.assertEqual(reply_manager._load_claims(), [])

    def test_partial_claim_reserves_only_unprocessed_ids(self):
        first = reply_manager.claim_new_messages(1, [1, 2])
        self.assertEqual(first['message_ids'], [1, 2])

        # Overlap with an active claim: only 3 is still free.
        second = reply_manager.claim_new_messages(1, [2, 3])
        self.assertEqual(second['message_ids'], [3])

        self.assertIsNone(reply_manager.claim_new_messages(1, [2]))
        self.assertIsNone(reply_manager.claim_messages(1, [2, 3]))

        reply_manager.release_claim(first['token'])
        reply_manager.release_claim(second['token'])

    def test_legacy_queue_blocks_partial_claim_but_new_ids_still_pass(self):
        Path(reply_manager.DATA_FILE).write_text(
            json.dumps([{'chat_id': 1, 'message_id': 41, 'status': 'sent'}]),
            encoding='utf-8',
        )
        result = reply_manager.claim_new_messages(1, [41, 42])
        self.assertEqual(result['message_ids'], [42])
        self.assertIsNone(reply_manager.claim_new_messages(1, [41]))

    def test_refresh_claim_extends_lease_but_never_revives_expired(self):
        token = reply_manager.claim_messages(1, [51], ttl_seconds=1)
        before = reply_manager._load_claims()[0]['expires_at']

        self.assertTrue(reply_manager.refresh_claim(token, ttl_seconds=600))
        after = reply_manager._load_claims()[0]['expires_at']
        self.assertGreater(after, before + 500)

        claims = reply_manager._load_claims()
        claims[0]['expires_at'] = 1
        reply_manager._save_claims(claims)

        self.assertFalse(reply_manager.refresh_claim(token, ttl_seconds=600))
        self.assertEqual(reply_manager._load_claims(), [])

    def test_refresh_claim_is_best_effort_on_write_error(self):
        token = reply_manager.claim_messages(1, [52])

        with patch.object(
            reply_manager,
            '_save_claims',
            side_effect=OSError('disk full'),
        ):
            self.assertFalse(reply_manager.refresh_claim(token))

        self.assertTrue(reply_manager.release_claim(token))

    def test_recovery_discards_previous_run_claims_but_keeps_queue(self):
        suggestion = reply_manager.add_suggestion(
            'a',
            'b',
            chat_id=1,
            message_ids=[60],
        )
        self.assertIsNotNone(suggestion)

        reply_manager._save_claims([
            {
                'token': 'old-token',
                'run_id': 'previous-run',
                'chat_id': 1,
                'message_ids': [61],
                'expires_at': time.time() + 600,
            },
            {
                'token': 'current-token',
                'run_id': reply_manager.RUN_ID,
                'chat_id': 1,
                'message_ids': [62],
                'expires_at': time.time() + 600,
            },
        ])

        self.assertEqual(reply_manager.recover_orphaned_claims(), 1)

        claims = reply_manager._load_claims()
        self.assertEqual([claim['token'] for claim in claims], ['current-token'])
        self.assertEqual(claims[0]['run_id'], reply_manager.RUN_ID)
        self.assertEqual(len(reply_manager.load_replies()), 1)

        # The orphaned ID is free again; completed queue IDs stay blocked.
        recovered = reply_manager.claim_new_messages(1, [61])
        self.assertEqual(recovered['message_ids'], [61])
        self.assertIsNone(reply_manager.claim_new_messages(1, [60]))

        reply_manager.release_claim(recovered['token'])


class Event:
    def __init__(self, chat_id, message_id, text='hello'):
        self.chat_id, self.id, self.raw_text = chat_id, message_id, text
        self.is_private = True
        self.get_sender = AsyncMock(return_value=SimpleNamespace(first_name='Test', username=None))
        self.get_input_chat = AsyncMock(return_value=chat_id)


class ReplyQualityTests(unittest.TestCase):
    def test_latest_message_and_context_are_passed_to_model(self):
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='خواهش می‌کنم'), finish_reason='stop')])
        history = [{'sender': 'me', 'text': 'older reply'}, {'sender': 'partner', 'text': 'older context'}]
        scenarios = ['Thanks for caring about me.', 'miss you', 'that was funny', 'why?', 'ok', 'I feel sad', 'what about that?', 'maybe']
        for message in scenarios:
            with self.subTest(message=message), patch.object(ai_engine, 'load_profile', return_value={'tone': 'casual'}), patch.object(ai_engine, 'create_chat_completion', return_value=response) as create:
                result = ai_engine.generate_reply(message, history, [{'category': 'tone', 'content': 'casual'}], {'profile': {'relationship_type': 'unknown'}}, 'memory')
                self.assertEqual(result, 'خواهش می‌کنم')
                prompts = create.call_args.kwargs['messages']
                self.assertIn(message, prompts[1]['content'])
                self.assertIn('older context', prompts[1]['content'])
                self.assertIn('older reply', prompts[1]['content'])
                self.assertIn('unknown', prompts[0]['content'])
                self.assertIn('memory', prompts[0]['content'])

    def test_history_retains_complete_labeled_recent_entries(self):
        history = [{'sender': 'partner', 'text': 'a' * 350} for _ in range(10)]
        history.append({'sender': 'me', 'text': 'recent answer'})
        result = ai_engine.format_history(history)
        self.assertLessEqual(len(result), ai_engine.MAX_HISTORY_CHARS)
        self.assertIn('من: recent answer', result)
        self.assertTrue(all(line.startswith(('طرف مقابل: ', 'من: ')) for line in result.splitlines()))

    def test_long_batch_keeps_latest_message(self):
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='ok'), finish_reason='stop')])
        with patch.object(ai_engine, 'load_profile', return_value={}), patch.object(ai_engine, 'create_chat_completion', return_value=response) as create:
            ai_engine.generate_reply('EARLY IMPORTANT QUESTION? ' + 'x' * 2000 + '\nLATEST MESSAGE')
            prompt = create.call_args.kwargs['messages'][1]['content']
            self.assertIn('EARLY IMPORTANT QUESTION?', prompt)
            self.assertIn('LATEST MESSAGE', prompt)


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        main.pending_messages.clear()
        main.chat_workers.clear()
        main.last_message_times.clear()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        for patcher in (
            patch.object(reply_manager, 'DATA_DIR', str(root)),
            patch.object(reply_manager, 'DATA_FILE', str(root / 'queue.json')),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def asyncTearDown(self):
        tasks = list(main.chat_workers.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        main.pending_messages.clear()
        main.chat_workers.clear()
        main.last_message_times.clear()


    @contextmanager
    def processing(self, generate_return='reply'):
        """Patch the heavy batch dependencies so only claim behavior is real."""
        memory_file = Path(self.temp.name) / 'memory.json'
        memory_file.touch()
        patches = {
            'memory_file': patch.object(main, 'get_memory_file', return_value=memory_file),
            'record': patch.object(main, 'record_incoming_message'),
            'history': patch.object(main, 'get_chat_history', new=AsyncMock(return_value=[])),
            'profile_load': patch.object(main, 'load_user_profile', return_value={}),
            'profile_due': patch.object(main, 'profile_analysis_is_due', return_value=True),
            'analyze': patch.object(main, 'analyze_user_profile'),
            'memory_learn': patch.object(main, 'learn_explicit_memory'),
            'behavior_learn': patch.object(main, 'learn_from_message'),
            'prefs': patch.object(main, 'load_learned_preferences', return_value=[]),
            'memory_context': patch.object(main, 'format_memory_context', return_value=''),
            'generate': patch.object(main, 'generate_reply', return_value=generate_return),
            'auto': patch.object(main, 'AUTO_REPLY', False),
        }
        mocks = {}
        try:
            for name, patcher in patches.items():
                mocks[name] = patcher.start()
            yield mocks
        finally:
            for patcher in patches.values():
                patcher.stop()

    async def test_duplicate_batch_is_claimed_before_expensive_work(self):
        client = SimpleNamespace(send_message=AsyncMock())
        event = Event(1, 10)
        with self.processing() as mocks:
            await main.process_message_batch(client, [event])
            await main.process_message_batch(client, [event])
        self.assertEqual(mocks['generate'].call_count, 1)
        self.assertEqual(mocks['record'].call_count, 1)
        self.assertEqual(mocks['analyze'].call_count, 1)
        self.assertEqual(mocks['memory_learn'].call_count, 1)
        self.assertEqual(mocks['behavior_learn'].call_count, 1)
        self.assertEqual(len(reply_manager.load_replies()), 1)
        self.assertEqual(reply_manager._load_claims(), [])

    async def test_concurrent_workers_claim_same_message_once(self):
        client = SimpleNamespace(send_message=AsyncMock())
        event = Event(1, 11)
        with self.processing() as mocks:
            await asyncio.gather(
                main.process_message_batch(client, [event]),
                main.process_message_batch(client, [event]),
            )
        self.assertEqual(mocks['generate'].call_count, 1)
        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_active_claim_blocks_without_queue_entry(self):
        client = SimpleNamespace(send_message=AsyncMock())
        token = reply_manager.claim_messages(1, [99])
        self.assertIsNotNone(token)
        with self.processing() as mocks:
            await main.process_message_batch(client, [Event(1, 99)])
        mocks['generate'].assert_not_called()
        mocks['record'].assert_not_called()
        self.assertTrue(reply_manager.release_claim(token))

    async def test_expired_claim_does_not_block(self):
        client = SimpleNamespace(send_message=AsyncMock())
        Path(reply_manager._get_claim_file()).write_text(json.dumps([{
            'token': 'expired',
            'chat_id': 1,
            'message_ids': [88],
            'expires_at': 1,
        }]), encoding='utf-8')
        with self.processing() as mocks:
            await main.process_message_batch(client, [Event(1, 88)])
        mocks['generate'].assert_called_once()

    async def test_legacy_queue_entry_blocks_claim_before_processing(self):
        client = SimpleNamespace(send_message=AsyncMock())
        Path(reply_manager.DATA_FILE).write_text(json.dumps([{
            'chat_id': 1,
            'message_id': 55,
            'status': 'sent',
        }]), encoding='utf-8')
        with self.processing() as mocks:
            await main.process_message_batch(client, [Event(1, 55)])
        mocks['generate'].assert_not_called()
        mocks['record'].assert_not_called()

    async def test_claim_is_scoped_to_chat(self):
        client = SimpleNamespace(send_message=AsyncMock())
        with self.processing() as mocks:
            await main.process_message_batch(client, [Event(1, 77)])
            await main.process_message_batch(client, [Event(2, 77)])
        self.assertEqual(mocks['generate'].call_count, 2)
        self.assertEqual(len(reply_manager.load_replies()), 2)

    async def test_failed_generation_releases_claim_for_retry(self):
        client = SimpleNamespace(send_message=AsyncMock())
        event = Event(1, 12)
        with self.processing(generate_return=None) as mocks:
            await main.process_message_batch(client, [event])
            self.assertEqual(reply_manager.load_replies(), [])
            self.assertEqual(reply_manager._load_claims(), [])
            mocks['generate'].return_value = 'reply'
            await main.process_message_batch(client, [event])
        self.assertEqual(mocks['generate'].call_count, 2)
        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_processing_exception_releases_claim_for_retry(self):
        client = SimpleNamespace(send_message=AsyncMock())
        event = Event(1, 13)
        with self.processing() as mocks:
            mocks['history'].side_effect = RuntimeError('offline')
            with self.assertRaises(RuntimeError):
                await main.process_message_batch(client, [event])
            self.assertEqual(reply_manager._load_claims(), [])
            mocks['history'].side_effect = None
            mocks['history'].return_value = []
            await main.process_message_batch(client, [event])
        mocks['generate'].assert_called_once()
        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_overlapping_batch_processes_only_new_ids(self):
        client = SimpleNamespace(send_message=AsyncMock())
        with self.processing() as mocks:
            await main.process_message_batch(
                client,
                [Event(1, 20), Event(1, 21)],
            )
            await main.process_message_batch(
                client,
                [Event(1, 21), Event(1, 22)],
            )

        self.assertEqual(mocks['generate'].call_count, 2)
        self.assertEqual(mocks['record'].call_count, 3)
        self.assertEqual(mocks['memory_learn'].call_count, 3)
        self.assertEqual(mocks['behavior_learn'].call_count, 3)

        queued = reply_manager.load_replies()
        self.assertEqual(len(queued), 2)
        self.assertEqual(queued[0]['message_ids'], [20, 21])
        self.assertEqual(queued[1]['message_ids'], [22])
        self.assertEqual(reply_manager._load_claims(), [])

    async def test_duplicate_events_in_one_batch_are_processed_once(self):
        client = SimpleNamespace(send_message=AsyncMock())

        with self.processing() as mocks:
            await main.process_message_batch(
                client,
                [Event(1, 29), Event(1, 29)],
            )

        self.assertEqual(mocks['generate'].call_count, 1)
        self.assertEqual(mocks['record'].call_count, 1)
        self.assertEqual(mocks['memory_learn'].call_count, 1)
        self.assertEqual(mocks['behavior_learn'].call_count, 1)

        queued = reply_manager.load_replies()
        self.assertEqual(len(queued), 1)
        self.assertEqual(queued[0]['message_ids'], [29])

    async def test_suggestion_save_failure_releases_claim_for_retry(self):
        client = SimpleNamespace(send_message=AsyncMock())
        event = Event(1, 23)

        with self.processing() as mocks:
            with patch.object(
                reply_manager,
                'save_replies',
                side_effect=OSError('disk full'),
            ):
                with self.assertRaises(OSError):
                    await main.process_message_batch(client, [event])

            self.assertEqual(reply_manager._load_claims(), [])
            self.assertEqual(reply_manager.load_replies(), [])

            await main.process_message_batch(client, [event])

        self.assertEqual(mocks['generate'].call_count, 2)
        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_profile_analysis_failure_does_not_block_reply(self):
        client = SimpleNamespace(send_message=AsyncMock())

        with self.processing() as mocks:
            mocks['analyze'].side_effect = RuntimeError('offline')
            await main.process_message_batch(client, [Event(1, 24)])

        self.assertEqual(mocks['generate'].call_count, 1)
        self.assertEqual(len(reply_manager.load_replies()), 1)
        self.assertEqual(reply_manager._load_claims(), [])

    async def test_failure_immediately_after_claim_releases_claim(self):
        client = SimpleNamespace(send_message=AsyncMock())
        event = Event(1, 25)

        with self.processing():
            with patch.object(
                main,
                '_process_validated_batch',
                side_effect=RuntimeError('boom'),
            ):
                with self.assertRaises(RuntimeError):
                    await main.process_message_batch(client, [event])

            self.assertEqual(reply_manager._load_claims(), [])
            self.assertEqual(reply_manager.load_replies(), [])

            await main.process_message_batch(client, [event])

        self.assertEqual(len(reply_manager.load_replies()), 1)

    async def test_cancellation_releases_claim(self):
        client = SimpleNamespace(send_message=AsyncMock())

        with self.processing(), patch.object(
            main,
            '_process_validated_batch',
            side_effect=asyncio.CancelledError,
        ):
            with self.assertRaises(asyncio.CancelledError):
                await main.process_message_batch(client, [Event(1, 28)])

        self.assertEqual(reply_manager._load_claims(), [])

    async def test_interrupted_run_claim_blocks_until_expiry(self):
        client = SimpleNamespace(send_message=AsyncMock())
        event = Event(1, 26)

        # Simulate a process that died immediately after claiming. The
        # persisted lease is loaded by the next run and blocks duplicates.
        token = reply_manager.claim_messages(1, [26])

        with self.processing() as mocks:
            await main.process_message_batch(client, [event])
            mocks['generate'].assert_not_called()

            claims = reply_manager._load_claims()
            self.assertEqual(len(claims), 1)
            claims[0]['expires_at'] = 1
            reply_manager._save_claims(claims)

            await main.process_message_batch(client, [event])

        mocks['generate'].assert_called_once()
        self.assertEqual(len(reply_manager.load_replies()), 1)
        self.assertFalse(reply_manager.release_claim(token))

    async def test_claim_is_refreshed_before_generation_and_save(self):
        client = SimpleNamespace(send_message=AsyncMock())

        with self.processing(), patch.object(
            main,
            'refresh_claim',
            return_value=True,
        ) as refresh:
            await main.process_message_batch(client, [Event(1, 27)])

        self.assertEqual(refresh.call_count, 2)

    async def test_private_empty_message_is_ignored_by_batch_processor(self):
        client = SimpleNamespace(send_message=AsyncMock())
        with patch.object(main, 'generate_reply') as generate:
            await main.process_message_batch(client, [Event(1, 1, '  ')])
            generate.assert_not_called()
            client.send_message.assert_not_awaited()

    async def test_batching_and_concurrent_chats(self):
        # Preload complete per-chat batches and run the workers directly. The
        # production delay only controls when an already-queued batch is
        # popped; it is not part of the grouping contract under test. This
        # avoids a scheduler-dependent race between arrival and worker start.
        batches = []
        async def process(client, events):
            batches.append((events[0].chat_id, [e.id for e in events]))
        now = asyncio.get_running_loop().time()
        main.pending_messages[1] = [Event(1, 1), Event(1, 2)]
        main.pending_messages[2] = [Event(2, 3)]
        main.last_message_times[1] = now
        main.last_message_times[2] = now
        with patch.object(main, 'MESSAGE_BATCH_DELAY', 0), patch.object(main, 'process_message_batch', side_effect=process):
            await asyncio.gather(
                main.chat_worker(None, 1),
                main.chat_worker(None, 2)
            )
        self.assertCountEqual(batches, [(1, [1, 2]), (2, [3])])

    async def test_workers_can_process_different_chats_simultaneously(self):
        entered = set()
        both_entered = asyncio.Event()
        async def process(client, events):
            entered.add(events[0].chat_id)
            if len(entered) == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=1)
        with patch.object(main, 'MESSAGE_BATCH_DELAY', 0), patch.object(main, 'process_message_batch', side_effect=process):
            await main.queue_message(None, Event(1, 1))
            await main.queue_message(None, Event(2, 2))
            await asyncio.gather(*list(main.chat_workers.values()))
        self.assertEqual(entered, {1, 2})
        self.assertTrue(both_entered.is_set())

    async def _process_with_auto_reply(self, enabled, send_error=None):
        client = SimpleNamespace(send_message=AsyncMock(side_effect=send_error, return_value=SimpleNamespace(id=99)))
        event = Event(1, 10)
        with tempfile.TemporaryDirectory() as directory:
            memory_file = Path(directory) / 'memory.json'
            memory_file.touch()
            with patch.object(main, 'AUTO_REPLY', enabled), \
                 patch.object(main, 'get_memory_file', return_value=memory_file), \
                 patch.object(main, 'record_incoming_message'), \
                 patch.object(main, 'get_chat_history', new=AsyncMock(return_value=[])), \
                 patch.object(main, 'load_user_profile', return_value={}), \
                 patch.object(main, 'profile_analysis_is_due', return_value=False), \
                 patch.object(main, 'learn_explicit_memory'), \
                 patch.object(main, 'learn_from_message'), \
                 patch.object(main, 'load_learned_preferences', return_value=[]), \
                 patch.object(main, 'format_memory_context', return_value=''), \
                 patch.object(main, 'generate_reply', return_value='reply'), \
                 patch.object(main, 'add_suggestion', return_value={'id': 'abc'}) as add, \
                 patch.object(main, 'update_status', return_value=True) as status:
                await main.process_message_batch(client, [event])
                return client, add, status

    async def test_auto_reply_disabled(self):
        with patch('builtins.print') as log:
            client, add, status = await self._process_with_auto_reply(False)
        client.send_message.assert_not_awaited()
        self.assertTrue(add.call_args.kwargs['requires_human'])
        status.assert_not_called()
        output = ' '.join(str(call) for call in log.call_args_list)
        self.assertNotIn('hello', output)
        self.assertNotIn("call('reply')", output)

    async def test_auto_reply_enabled_uses_mock_only(self):
        client, add, status = await self._process_with_auto_reply(True)
        client.send_message.assert_awaited_once()
        self.assertFalse(add.call_args.kwargs['requires_human'])
        self.assertEqual(status.call_args_list[-1].args, ('abc', 'sent'))

    async def test_send_failure_is_handled(self):
        client, _, status = await self._process_with_auto_reply(True, RuntimeError('offline'))
        client.send_message.assert_awaited_once()
        self.assertEqual(status.call_args_list[-1].args, ('abc', 'send_failed'))



class FakeGroqError(Exception):
    def __init__(self, status_code=None, headers=None, message='Groq error'):
        super().__init__(message)
        self.status_code = status_code
        self.response = SimpleNamespace(status_code=status_code, headers=headers or {})


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeGroqClient:
    def __init__(self, outcomes):
        self.chat = SimpleNamespace(completions=FakeCompletions(outcomes))


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds)


class GroqManagerTests(unittest.TestCase):
    def setUp(self):
        self.previous_cooldown = groq_manager._cooldown_until
        self.previous_slots = groq_manager._request_slots
        self.clock = FakeClock()
        groq_manager._cooldown_until = 0.0
        groq_manager._request_slots = threading.BoundedSemaphore(2)

        self.addCleanup(self._restore_state)

        fake_time = SimpleNamespace(
            monotonic=self.clock.monotonic,
            sleep=self.clock.sleep,
        )

        for patcher in (
            patch.object(groq_manager, 'time', fake_time),
            patch.object(groq_manager.random, 'uniform', return_value=0.0),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _restore_state(self):
        groq_manager._cooldown_until = self.previous_cooldown
        groq_manager._request_slots = self.previous_slots

    def _response(self, text='ok'):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=text),
                    finish_reason='stop',
                )
            ]
        )

    def test_parse_duration_common_formats(self):
        self.assertEqual(groq_manager._parse_duration('2'), 2.0)
        self.assertAlmostEqual(groq_manager._parse_duration('7.6s'), 7.6)
        self.assertAlmostEqual(groq_manager._parse_duration('2m59.5s'), 179.5)
        self.assertAlmostEqual(groq_manager._parse_duration('500ms'), 0.5)
        self.assertAlmostEqual(groq_manager._parse_duration('1h'), 3600.0)
        self.assertIsNone(groq_manager._parse_duration(None))
        self.assertIsNone(groq_manager._parse_duration('not-a-delay'))

    def test_retry_after_header_is_respected(self):
        error = FakeGroqError(429, {'retry-after': '2.5'}, 'rate limited')
        self.assertAlmostEqual(groq_manager._get_retry_delay(error), 2.5)

    def test_reset_tokens_header_is_used_when_retry_after_is_absent(self):
        error = FakeGroqError(429, {'x-ratelimit-reset-tokens': '3s'}, 'rate limited')
        self.assertAlmostEqual(groq_manager._get_retry_delay(error), 3.0)

    def test_fractional_delay_in_error_message_is_not_truncated(self):
        error = FakeGroqError(429, {}, 'Please try again in 7.6s.')
        self.assertAlmostEqual(groq_manager._get_retry_delay(error), 7.6)

    def test_retryable_status_classification(self):
        plain = Exception('offline')
        self.assertTrue(groq_manager._is_retryable(plain, 429))
        self.assertTrue(groq_manager._is_retryable(plain, 503))
        self.assertFalse(groq_manager._is_retryable(plain, 400))
        timeout_error = type('APITimeoutError', (Exception,), {})('timeout')
        self.assertTrue(groq_manager._is_retryable(timeout_error, None))

    def test_successful_request(self):
        response = self._response()
        client = FakeGroqClient([response])

        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            result = groq_manager.create_chat_completion(model='test', messages=[])

        self.assertIs(result, response)
        self.assertEqual(client.chat.completions.calls, 1)
        self.assertEqual(self.clock.now, 1000.0)

    def test_rate_limit_retry_succeeds_through_manager(self):
        response = self._response()
        client = FakeGroqClient([
            FakeGroqError(429, {'retry-after': '1'}, 'rate limited'),
            response,
        ])
        start = self.clock.now

        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            result = groq_manager.create_chat_completion(model='test', messages=[])

        self.assertIs(result, response)
        self.assertEqual(client.chat.completions.calls, 2)
        self.assertGreaterEqual(self.clock.now - start, 1.0)

    def test_non_retryable_error_is_not_retried(self):
        error = FakeGroqError(400, {}, 'bad request')
        client = FakeGroqClient([error])
        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            with self.assertRaises(FakeGroqError):
                groq_manager.create_chat_completion(model='test', messages=[])
        self.assertEqual(client.chat.completions.calls, 1)

    def test_timeout_is_retried_up_to_the_limit(self):
        timeout_type = type('APITimeoutError', (Exception,), {})
        client = FakeGroqClient([timeout_type('timeout') for _ in range(3)])
        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            with self.assertRaises(timeout_type):
                groq_manager.create_chat_completion(model='test', messages=[])
        self.assertEqual(client.chat.completions.calls, 3)

    def test_http_500_is_retried(self):
        response = self._response()
        client = FakeGroqClient([
            FakeGroqError(500, {}, 'server error'),
            response,
        ])
        start = self.clock.now

        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            result = groq_manager.create_chat_completion(model='test', messages=[])

        self.assertIs(result, response)
        self.assertEqual(client.chat.completions.calls, 2)
        # First backoff is 2**1 = 2 seconds (jitter is zero in tests).
        self.assertGreaterEqual(self.clock.now - start, 2.0)

    def test_connection_timeout_is_retried(self):
        timeout_type = type('APITimeoutError', (Exception,), {})
        response = self._response()
        client = FakeGroqClient([timeout_type('timeout'), response])

        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            result = groq_manager.create_chat_completion(model='test', messages=[])

        self.assertIs(result, response)
        self.assertEqual(client.chat.completions.calls, 2)

    def test_connection_error_is_retried(self):
        connection_type = type('APIConnectionError', (Exception,), {})
        response = self._response()
        client = FakeGroqClient([connection_type('offline'), response])

        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            result = groq_manager.create_chat_completion(model='test', messages=[])

        self.assertIs(result, response)
        self.assertEqual(client.chat.completions.calls, 2)

    def test_retry_after_http_date_is_parsed(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime

        retry_at = datetime.now(timezone.utc) + timedelta(seconds=30)
        header = format_datetime(retry_at, usegmt=True)
        error = FakeGroqError(429, {'retry-after': header}, 'rate limited')

        delay = groq_manager._get_retry_delay(error)
        self.assertGreaterEqual(delay, 20.0)
        self.assertLessEqual(delay, 31.0)

    def test_status_code_string_is_normalized(self):
        error = FakeGroqError(429, {}, 'rate limited')
        error.status_code = '429'
        self.assertEqual(groq_manager._get_status_code(error), 429)

        error.status_code = 'not-a-number'
        self.assertIsNone(groq_manager._get_status_code(error))

    def test_shared_cooldown_delays_the_next_request(self):
        limited = FakeGroqClient([
            FakeGroqError(429, {'retry-after': '7'}, 'rate limited')
        ])
        normal = FakeGroqClient([self._response()])

        with patch.object(
            groq_manager,
            'get_groq_client',
            side_effect=[limited, normal],
        ), patch.object(groq_manager, 'MAX_RETRIES', 1):
            with self.assertRaises(FakeGroqError):
                groq_manager.create_chat_completion(model='test', messages=[])

            start = self.clock.now
            result = groq_manager.create_chat_completion(
                model='test',
                messages=[],
            )

        self.assertIsNotNone(result)
        self.assertGreaterEqual(self.clock.now - start, 7.0)
        self.assertEqual(normal.chat.completions.calls, 1)

    def test_failed_request_releases_its_slot(self):
        bad = FakeGroqClient([FakeGroqError(400, {}, 'bad request')])
        good = FakeGroqClient([self._response()])

        with patch.object(
            groq_manager,
            '_request_slots',
            threading.BoundedSemaphore(1),
        ), patch.object(
            groq_manager,
            'get_groq_client',
            side_effect=[bad, good],
        ):
            with self.assertRaises(FakeGroqError):
                groq_manager.create_chat_completion(model='test', messages=[])

            result = groq_manager.create_chat_completion(
                model='test',
                messages=[],
            )

        self.assertIsNotNone(result)
        self.assertEqual(good.chat.completions.calls, 1)

    def test_simultaneous_requests_are_bounded(self):
        class Probe:
            def __init__(self):
                self.lock = threading.Lock()
                self.active = 0
                self.max_active = 0
                self.started = 0
                self.release = threading.Event()

            def create(self, **kwargs):
                with self.lock:
                    self.active += 1
                    self.started += 1
                    self.max_active = max(self.max_active, self.active)
                self.release.wait(2)
                with self.lock:
                    self.active -= 1
                return response

        response = self._response()
        probe = Probe()
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=probe)
        )

        with patch.object(groq_manager, 'get_groq_client', return_value=client):
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [
                    executor.submit(
                        groq_manager.create_chat_completion,
                        model='test',
                        messages=[],
                    )
                    for _ in range(4)
                ]

                deadline = time.monotonic() + 1.0
                while probe.started < 2 and time.monotonic() < deadline:
                    time.sleep(0.005)

                self.assertGreaterEqual(probe.started, 2)
                probe.release.set()

                results = [
                    future.result(timeout=2)
                    for future in futures
                ]

        self.assertEqual(len(results), 4)
        self.assertLessEqual(probe.max_active, 2)
        self.assertEqual(probe.max_active, 2)


class AnalyzerTests(unittest.TestCase):
    def test_analyzer_uses_shared_manager(self):
        response = SimpleNamespace(choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"tone": "casual"}'),
                finish_reason='stop'
            )
        ])
        with patch.object(analyzer, 'create_chat_completion', return_value=response) as create:
            result = analyzer.run_analysis(None, 'sample text', 'writing')
        self.assertEqual(result, {'tone': 'casual'})
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs['model'], analyzer.MODEL)
        self.assertEqual(create.call_args.kwargs['response_format'], {'type': 'json_object'})
        self.assertFalse(hasattr(analyzer, 'Groq'))

    def test_analyzer_rejects_token_limited_output(self):
        response = SimpleNamespace(choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{}'),
                finish_reason='length'
            )
        ])
        with patch.object(analyzer, 'create_chat_completion', return_value=response):
            with self.assertRaises(ValueError):
                analyzer.run_analysis(None, 'sample text', 'writing')

    def test_analyzer_rejects_empty_choices(self):
        with patch.object(
            analyzer,
            'create_chat_completion',
            return_value=SimpleNamespace(choices=[]),
        ):
            with self.assertRaises(ValueError):
                analyzer.run_analysis(None, 'sample text', 'conversation')


if __name__ == '__main__':
    unittest.main()
