"""Preprocessing utilities for Amharic text."""
import re
import unicodedata

# Ethiopic combining marks (gemination/vowel length). U+1350-U+135A are real
# letters such as ፐ, ፕ and ፖ, so they must be kept.
_MARKS = re.compile(r"[\u135D-\u135F]")
_INVISIBLE = re.compile(r"[\u200B-\u200F\u2060\uFEFF]")

_TOKEN = re.compile(
    r"https?://\S+|t\.me/\S+"          # links
    r"|@\w+"                           # Telegram usernames
    r"|\+?\d+(?:[.,]\d+)*"             # phone numbers, 3700 and 1,500
    r"|[^\W\d_\u1361-\u1368]+(?:['’/.][^\W\d_\u1361-\u1368]+)*"  # words, including ት/ቤት
)


def normalize_text(text: str) -> str:
    """Unify Unicode forms, drop combining marks and collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)  # also turns 𝐁𝐨𝐥𝐝 letters into plain ones
    text = _INVISIBLE.sub("", _MARKS.sub("", text))
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list:
    """Split text into words, numbers, links and usernames; drop punctuation.

    Digits are separated from letters, so '3700ብር' gives ['3700', 'ብር'].
    """
    return _TOKEN.findall(text)


def preprocess_record(record: dict) -> dict:
    """Return a copy of a message with `normalized` and `tokens` added."""
    normalized = normalize_text(record.get("text") or "")
    return {**record, "normalized": normalized, "tokens": tokenize(normalized)}
