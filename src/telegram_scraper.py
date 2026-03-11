"""Telegram scraping/ingestion utilities."""

from telethon import TelegramClient, events
import os
import json
import asyncio

API_ID = 28220184  # Replace with your actual API ID
API_HASH = 'a83d94ed9c0fdc78bf13584c40e35032'  # Replace with your actual API Hash

# list of channel usernames or IDs to scrape
CHANNELS = [
    # fill with at least five Ethiopian e-commerce channels
    '@ZemenExpress',
    '@ethio_brand_collection',
    '@Shewabrand',
    '@gebeyaadama',
    '@forfreemarket',
]

client = TelegramClient('session', API_ID, API_HASH)

# make sure output directories exist
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/preprocessed', exist_ok=True)
os.makedirs('data/media', exist_ok=True)

# define file paths relative to project root
base_dir = os.path.dirname(os.path.dirname(__file__))
raw_file = os.path.join(base_dir, 'data', 'raw', 'messages.jsonl')
preprocessed_file = os.path.join(base_dir, 'data', 'preprocessed', 'messages.jsonl')
media_dir = os.path.join(base_dir, 'data', 'media')

@client.on(events.NewMessage(chats=CHANNELS))
async def handler(event):
    msg = event.message
    data = {
        'id': msg.id,
        'date': msg.date.isoformat(),
        'chat': event.chat_id,
        'sender': msg.sender_id,
        'text': msg.message or '',
        'views': getattr(msg, 'views', None),
        'media': None,
    }
    # if there's a media attachment, download it locally and record the path
    if msg.media:
        try:
            path = await msg.download_media(file=os.path.join(media_dir, str(msg.id)))  # will save in cwd
            data['media'] = path
        except Exception as e:
            print(f"Failed to download media for {msg.id}: {e}")

    # write raw record
    with open(raw_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")

    # also write preprocessed text version
    try:
        from .preprocessing import preprocess_record
        prep = preprocess_record(data)
        with open(preprocessed_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(prep, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"Preprocessing failed for {msg.id}: {e}")

async def main():
    await client.start()
    print("Fetching historical messages...")
    for channel in CHANNELS:
        try:
            async for message in client.iter_messages(channel, limit=100):  # Fetch last 100 messages per channel
                data = {
                    'id': message.id,
                    'date': message.date.isoformat(),
                    'chat': channel,
                    'sender': message.sender_id,
                    'text': message.message or '',
                    'views': getattr(message, 'views', None),
                    'media': None,
                }
                if message.media:
                    try:
                        path = await message.download_media(file=os.path.join(media_dir, str(message.id)))
                        data['media'] = path
                    except Exception as ex:
                        print(f"media download error: {ex}")

                with open(raw_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")

                # preprocess immediately
                try:
                    from .preprocessing import preprocess_record
                    prep = preprocess_record(data)
                    with open(preprocessed_file, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(prep, ensure_ascii=False) + "\n")
                except Exception as ex:
                    print(f"Preprocessing failed: {ex}")
        except Exception as e:
            print(f"Error fetching from {channel}: {e}")
    print("Historical data fetched. Listening for new messages...")
    await client.run_until_disconnected()

if __name__ == '__main__':
    asyncio.run(main())
