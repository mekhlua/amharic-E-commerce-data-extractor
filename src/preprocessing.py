"""Preprocessing utilities for Amharic text."""
import re

# Basic cleaning functions

def normalize_text(text: str) -> str:
    """Perform normalization on Amharic text (remove diacritics, fix spacing).

    Currently this is a simple implementation; real rules would handle
    diacritic removal, character normalization, and common typo fixes.
    """
    # trim whitespace and collapse multiple spaces
    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    # remove common diacritic characters (U+1350–U+135A) used in Ge'ez
    text = re.sub(r"[\u1350-\u135A]", "", text)

    # normalize any other patterns here (placeholder)
    return text


def tokenize(text: str) -> list:
    """Simple tokenizer for Amharic text.

    This currently splits on whitespace and punctuation.  In a realistic
    pipeline you'd substitute a dedicated Amharic tokenizer or use a
    pretrained tokenizer from HuggingFace.
    """
    # capture words in Ethiopic range or ascii word characters
    tokens = re.findall(r"[\w\u1200-\u137F]+", text)
    return tokens


def preprocess_record(record: dict) -> dict:
    """Apply normalization/tokenization to the "text" field of a message record.

    Maintains the rest of the metadata unchanged and adds `tokens`.
    """
    text = record.get('text', '')
    norm = normalize_text(text)
    toks = tokenize(norm)
    new = record.copy()
    new['normalized'] = norm
    new['tokens'] = toks
    return new


if __name__ == '__main__':
    example = "እባክዎ ከእባኮት ውስጥ ይገቡ"
    print(tokenize(normalize_text(example)))
    rec = {'id': 1, 'text': example}
    print(preprocess_record(rec))
