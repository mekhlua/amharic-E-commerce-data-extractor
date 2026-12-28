"""Collect channel history from Telegram's public web previews (t.me/s/<channel>).

Needs no API key or login, so anyone can rebuild the dataset:

    python -m src.web_scraper --limit 500

Use ``src.telegram_scraper`` instead for live messages or media downloads.
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from .preprocessing import preprocess_record

CHANNELS = [
    "ZemenExpress",
    "ethio_brand_collection",
    "Shewabrand",
    "gebeyaadama",
    "forfreemarket",
]
ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "raw" / "messages.jsonl"
PREPROCESSED_FILE = ROOT / "data" / "preprocessed" / "messages.jsonl"


def parse_views(text):
    """Convert Telegram's short counts ('700', '1.62K', '2M') to an int."""
    match = re.fullmatch(r"([\d.]+)([KM]?)", (text or "").strip())
    if not match:
        return None
    return round(float(match[1]) * {"": 1, "K": 1_000, "M": 1_000_000}[match[2]])


def parse_page(html, channel):
    """Return the message records on one preview page, oldest first."""
    records = []
    for node in BeautifulSoup(html, "html.parser").select("div.tgme_widget_message[data-post]"):
        when = node.select_one("a.tgme_widget_message_date time[datetime]")
        if when is None:  # service messages such as "channel photo updated"
            continue
        body = node.select_one("div.js-message_text")
        if body:
            for br in body.find_all("br"):
                br.replace_with("\n")
        views = node.select_one("span.tgme_widget_message_views")
        media = None
        if node.select_one("a.tgme_widget_message_photo_wrap"):
            media = "photo"
        elif node.select_one(".tgme_widget_message_video_player"):
            media = "video"
        records.append({
            "id": int(node["data-post"].split("/")[-1]),
            "date": when["datetime"],
            "chat": f"@{channel}",
            "text": body.get_text().replace("\xa0", " ").strip() if body else "",
            "views": parse_views(views.get_text()) if views else None,
            "media": media,
        })
    return records


def fetch_channel(channel, limit, session, delay=1.0):
    """Page backwards through a channel until `limit` messages or its start."""
    seen, before = {}, None
    while len(seen) < limit:
        response = session.get(
            f"https://t.me/s/{channel}",
            params={"before": before} if before else None,
            timeout=30,
        )
        response.raise_for_status()
        page = [r for r in parse_page(response.text, channel) if r["id"] not in seen]
        if not page:
            break
        seen.update((r["id"], r) for r in page)
        before = min(seen)
        time.sleep(delay)
    return sorted(seen.values(), key=lambda r: r["id"], reverse=True)[:limit]


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", nargs="+", default=CHANNELS)
    parser.add_argument("--limit", type=int, default=500, help="messages per channel")
    args = parser.parse_args()

    records = []
    with requests.Session() as session:
        for channel in args.channels:
            found = fetch_channel(channel, args.limit, session)
            print(f"@{channel}: {len(found)} messages, {sum(bool(r['text']) for r in found)} with text")
            records += found
    write_jsonl(RAW_FILE, records)
    write_jsonl(PREPROCESSED_FILE, [preprocess_record(r) for r in records])
    print(f"Saved {len(records)} messages to {RAW_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
