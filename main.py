
import asyncio

from telethon import events

from config import (
    AUTO_REPLY,
    validate_config
)

from telegram_client import connect_telegram
from ai_engine import generate_reply

from reply_manager import (
    add_suggestion,
    update_status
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


MAX_HISTORY = 10

# زمان انتظار بعد از آخرین پیام مخاطب
MESSAGE_BATCH_DELAY = 1.2

# صف و worker مستقل برای هر مخاطب
pending_messages = {}
chat_workers = {}
last_message_times = {}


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
        excluded_message_ids = set(excluded_message_ids)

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
            f"[-] History loading error: {error}"
        )

        return []


# -----------------------------------------
# PROCESS MESSAGE BATCH
# -----------------------------------------

async def process_message_batch(client, events_batch):

    if not events_batch:
        return

    chat_id = events_batch[0].chat_id

    valid_events = []

    for event in events_batch:

        if not event.is_private:
            continue

        message = (event.raw_text or "").strip()

        if message:
            valid_events.append(event)

    if not valid_events:
        print("[-] Empty batch. Ignored.")
        return

    messages_text = [
        event.raw_text.strip()
        for event in valid_events
    ]

    combined_message = "\n".join(messages_text)

    message_ids = [
        event.id
        for event in valid_events
    ]

    last_event = valid_events[-1]

    print("\n================================")
    print(f"[+] Processing chat: {chat_id}")
    print(f"[+] Batch size: {len(valid_events)}")
    print("[+] Combined message:")
    print(combined_message)

    # ---------------------------------
    # INITIALIZE MEMORY FILE
    # ---------------------------------

    try:

        memory_file = get_memory_file(chat_id)

        if not memory_file.exists():

            memory_data = load_memory(chat_id)

            save_memory(
                chat_id,
                memory_data
            )

            print(
                "[+] Memory file created for this chat."
            )

    except Exception as error:

        print(
            f"[-] Memory initialization error: {error}"
        )

    # ---------------------------------
    # GET SENDER INFORMATION
    # ---------------------------------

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

    # ---------------------------------
    # RECORD INCOMING MESSAGES
    # ---------------------------------

    for _ in valid_events:

        try:

            await asyncio.to_thread(
                record_incoming_message,
                chat_id,
                display_name,
                username
            )

        except Exception as error:

            print(
                f"[-] User profile recording error: {error}"
            )

    # ---------------------------------
    # GET CHAT HISTORY
    # ---------------------------------

    history = await get_chat_history(
        client,
        last_event,
        excluded_message_ids=message_ids
    )

    print("\n[DEBUG] Last 5 history messages:")

    for item in history[-5:]:
        print(item)

    print(
        f"[+] Loaded {len(history)} previous messages."
    )

    # ---------------------------------
    # LOAD RECIPIENT PROFILE
    # ---------------------------------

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
            f"[-] Recipient profile loading error: {error}"
        )

    # ---------------------------------
    # UPDATE RECIPIENT PROFILE
    # ---------------------------------

    try:

        profile_due = await asyncio.to_thread(
            profile_analysis_is_due,
            recipient_profile
        )

        if profile_due:

            print(
                "[+] Recipient profile analysis is due."
            )

            await asyncio.to_thread(
                analyze_user_profile,
                chat_id,
                history,
                combined_message
            )

            recipient_profile = await asyncio.to_thread(
                load_user_profile,
                chat_id
            )

            if not isinstance(recipient_profile, dict):
                recipient_profile = {}

    except Exception as error:

        print(
            f"[-] Profile analysis error: {error}"
        )

    # ---------------------------------
    # LEARN EXPLICIT MEMORY
    # ---------------------------------

    for message in messages_text:

        try:

            memory_saved = await asyncio.to_thread(
                learn_explicit_memory,
                chat_id,
                message
            )

            if memory_saved:
                print("[+] Explicit memory updated.")

        except Exception as error:

            print(
                f"[-] Memory learning error: {error}"
            )

    # ---------------------------------
    # LEARN BEHAVIORAL PREFERENCES
    # ---------------------------------

    learning_history = list(history)

    for event, message in zip(valid_events, messages_text):

        try:

            await asyncio.to_thread(
                learn_from_message,
                message,
                learning_history,
                chat_id
            )

            learning_history.append({
                "sender": "partner",
                "text": message,
                "message_id": event.id
            })

        except Exception as error:

            print(
                f"[-] Behavioral learning error: {error}"
            )

    # ---------------------------------
    # LOAD CHAT-SPECIFIC DATA
    # ---------------------------------

    try:

        learned_preferences = await asyncio.to_thread(
            load_learned_preferences,
            chat_id
        )

    except Exception as error:

        print(
            f"[-] Preference loading error: {error}"
        )

        learned_preferences = []

    try:

        memory_context = await asyncio.to_thread(
            format_memory_context,
            chat_id
        )

    except Exception as error:

        print(
            f"[-] Memory context error: {error}"
        )

        memory_context = ""

    # ---------------------------------
    # GENERATE REPLY
    # ---------------------------------

    print("[+] Generating reply...")

    reply = await asyncio.to_thread(
        generate_reply,
        combined_message,
        history,
        learned_preferences,
        recipient_profile,
        memory_context
    )

    if not reply:

        print("[-] No reply generated!")
        return

    print("\n[+] Suggested reply:")
    print(reply)

    # ---------------------------------
    # SAVE SUGGESTION
    # ---------------------------------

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

        print("[-] Suggestion was not saved.")
        print("[-] Message batch will not be sent.")
        return

    print("[+] Suggestion added to queue.")

    # ---------------------------------
    # AUTO REPLY CHECK
    # ---------------------------------

    if not AUTO_REPLY:

        print("[+] Auto-send is disabled.")
        print("[+] Nothing was sent to Telegram.")

        return

    # ---------------------------------
    # UPDATE STATUS
    # ---------------------------------

    status_updated = update_status(
        result["id"],
        "sending"
    )

    if not status_updated:

        print("[-] Could not update sending status.")
        return

    # ---------------------------------
    # SEND REPLY
    # ---------------------------------

    try:

        print("[+] Sending reply to Telegram...")

        input_chat = await last_event.get_input_chat()

        sent_message = await client.send_message(
            input_chat,
            reply,
            reply_to=last_event.id
        )

        update_status(
            result["id"],
            "sent"
        )

        print("[+] Reply sent successfully!")

        print(
            f"[+] Telegram message ID: {sent_message.id}"
        )

    except Exception as error:

        update_status(
            result["id"],
            "send_failed"
        )

        print(
            f"[-] Telegram send error: {error}"
        )

        print(
            "[-] Reply was not confirmed as sent."
        )


# -----------------------------------------
# CHAT WORKER
# -----------------------------------------

async def chat_worker(client, chat_id):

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

            remaining = MESSAGE_BATCH_DELAY - elapsed

            if remaining > 0:
                await asyncio.sleep(remaining)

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
                    f"[-] Batch processing error for chat {chat_id}: {error}"
                )

    finally:

        chat_workers.pop(chat_id, None)

        # اگر حین پایان worker پیام جدید رسیده باشد
        if pending_messages.get(chat_id):

            chat_workers[chat_id] = asyncio.create_task(
                chat_worker(client, chat_id)
            )

        else:

            last_message_times.pop(
                chat_id,
                None
            )


# -----------------------------------------
# QUEUE INCOMING MESSAGE
# -----------------------------------------

async def queue_message(client, event):

    if not event.is_private:
        return

    chat_id = event.chat_id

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

    worker = chat_workers.get(chat_id)

    if worker is None or worker.done():

        chat_workers[chat_id] = asyncio.create_task(
            chat_worker(client, chat_id)
        )


# -----------------------------------------
# MAIN
# -----------------------------------------

async def main():

    try:

        validate_config()

        print("[+] Configuration checked.")

        client = await connect_telegram()

        print("[+] Telegram connected!")
        print("[+] AI reply system is active.")

        if AUTO_REPLY:

            print("[!] AUTO-REPLY IS ENABLED!")

            print(
                "[!] Generated replies will be sent automatically."
            )

        else:

            print("[+] Auto-send is disabled.")
            print("[+] Replies will only be saved as suggestions.")

        print("[+] Monitoring all private chats...")

        print(
            f"[+] Message batching delay: {MESSAGE_BATCH_DELAY} seconds"
        )

        print("[+] Independent chat workers are active.")
        print("[+] Waiting for messages...")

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
                    f"[-] Message queue error: {error}"
                )

        await client.run_until_disconnected()

    except KeyboardInterrupt:

        print(
            "\n[+] Program stopped by user."
        )

    except Exception as error:

        print(
            f"[-] Main error: {error}"
        )


# -----------------------------------------
# ENTRY POINT
# -----------------------------------------

if __name__ == "__main__":

    asyncio.run(main())
