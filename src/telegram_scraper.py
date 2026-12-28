"""Live Telegram ingestion with media downloads (needs your own API key).

Create a key at https://my.telegram.org, then:

    export TELEGRAM_API_ID=... TELEGRAM_API_HASH=...
    python -m src.telegram_scraper

For history only, ``python -m src.web_scraper`` works without a key.
"""
import asyncio
import json
import os

from telethon import TelegramClient, events

from .preprocessing import preprocess_record
from .web_scraper import CHANNELS, PREPROCESSED_FILE, RAW_FILE, ROOT

MEDIA_DIR = ROOT / "data" / "media"


def load_seen():
    """Return (channel, id) of saved messages so reruns add no duplicates."""
    if not RAW_FILE.exists():
        return set()
    with open(RAW_FILE, encoding="utf-8") as f:
        return {(r["chat"], r["id"]) for r in map(json.loads, f)}


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def save_message(message, channel, seen):
    if (channel, message.id) in seen:
        return
    media = None
    if message.media:
        try:
            # ids repeat between channels, so each channel gets its own folder
            media = await message.download_media(file=str(MEDIA_DIR / channel.strip("@") / str(message.id)))
        except Exception as error:
            print(f"Media download failed for {channel}/{message.id}: {error}")
    record = {
        "id": message.id,
        "date": message.date.isoformat(),
        "chat": channel,
        "text": message.message or "",
        "views": message.views,
        "media": media,
    }
    append_jsonl(RAW_FILE, record)
    append_jsonl(PREPROCESSED_FILE, preprocess_record(record))
    seen.add((channel, message.id))


async def main(limit=100):
    try:
        api_id, api_hash = int(os.environ["TELEGRAM_API_ID"]), os.environ["TELEGRAM_API_HASH"]
    except KeyError as missing:
        raise SystemExit(f"Set {missing} first; see the top of this file.")
    for folder in (RAW_FILE.parent, PREPROCESSED_FILE.parent, MEDIA_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    seen = load_seen()
    async with TelegramClient("session", api_id, api_hash) as client:
        for channel in CHANNELS:
            async for message in client.iter_messages(channel, limit=limit):
                await save_message(message, f"@{channel}", seen)

        @client.on(events.NewMessage(chats=CHANNELS))
        async def on_message(event):
            chat = await event.get_chat()
            await save_message(event.message, f"@{chat.username}", seen)

        print("History saved. Listening for new messages (Ctrl+C to stop)...")
        await client.run_until_disconnected()


if __name__ == "__main__":
    asyncio.run(main())
