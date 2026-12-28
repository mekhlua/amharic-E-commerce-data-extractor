"""Build the CoNLL training file from the reviewed annotations.

Product spans are chosen per message in ``annotations/products.tsv``. Prices
and addresses follow fixed patterns, so they are labelled by the rules below.

    python -m src.labeling
"""
import json
from pathlib import Path

from .preprocessing import normalize_text, tokenize

ROOT = Path(__file__).resolve().parent.parent
MESSAGES = ROOT / "data" / "preprocessed" / "messages.jsonl"
PRODUCTS = ROOT / "annotations" / "products.tsv"
CONLL = ROOT / "annotations" / "ner_conll.txt"

PRICE_WORDS = {"ዋጋ", "ዋጋዉ", "ዋጋው", "price"}
CURRENCY = {"ብር", "ብ", "birr", "etb"}
UNITS = {"cm", "ሳሜ", "ግ", "g", "kg", "ml", "l", "pc", "pcs", "w", "watt"}
LOCATIONS = [
    "መገናኛ መሰረት ደፋር ሞል",
    "ሜክሲኮ ኮሜርስ ጀርባ መዚድ ፕላዛ",
    "ድሬዳዋ አሸዋ ሚና ህንፃ",
    "dire dawa ashewa mina mall",
    "ፒያሳ ጣይቱ ሆቴል",
    "አዳማ ፖስታ ቤት ሶሬቲ ሞል",
    "አዳማ ፖስታ ቤት",
    "ሶሬቲ ሞል",
    "አዲስአበባ መገናኛ",
    "አዲስ አበባ መገናኛ",
    "ዋአች ህንፃ",
    "ኪኔሬት ሞል",
    "ኪኔሬት ታዎር",
    "3M city mall",
    "ታይዋ የገበያ አዳራሽ",
    "ሳጲያን ድሬ ምል",
    "ቢራ ምል",
    "ፒያሳ ጣይቱ",
    "ፒያሳ",
    "መገናኛ",
]


def to_conll(tokens: list, labels: list) -> str:
    """Return a CoNLL-formatted string for one message."""
    return "".join(f"{t}\t{l}\n" for t, l in zip(tokens, labels, strict=True)) + "\n"


def read_conll(path) -> list:
    """Read a CoNLL file into a list of (tokens, labels); '# ' lines are message ids."""
    messages, tokens, labels, name = [], [], [], None
    for line in [*Path(path).read_text(encoding="utf-8").splitlines(), ""]:
        if line.startswith("# "):
            name = line[2:]
        elif line.strip():
            token, label = line.split("\t")
            tokens.append(token)
            labels.append(label)
        elif tokens:
            messages.append({"name": name, "tokens": tokens, "labels": labels})
            tokens, labels = [], []
    return messages


def mark(labels, start, end, entity):
    """Label tokens[start:end] unless part of it is already labelled."""
    if all(label == "O" for label in labels[start:end]):
        labels[start:end] = [f"B-{entity}"] + [f"I-{entity}"] * (end - start - 1)


def mark_phrase(tokens, labels, phrase, entity) -> int:
    """Label every occurrence of a phrase; return how many were found."""
    lowered = [t.lower() for t in tokens]
    target = [t.lower() for t in tokenize(normalize_text(phrase))]
    found = 0
    for i in range(len(tokens) - len(target) + 1):
        if lowered[i:i + len(target)] == target:
            mark(labels, i, i + len(target), entity)
            found += 1
    return found


def is_amount(token) -> bool:
    digits = token.replace(",", "")
    return digits.isdigit() and 2 <= len(digits) <= 6


def mark_prices(tokens, labels):
    """Label amounts that touch a price word or a currency, e.g. 'ዋጋ 1000 ብር'."""
    lowered = [t.lower() for t in tokens]
    i = 0
    while i < len(tokens):
        start = i
        if lowered[i] in PRICE_WORDS:
            i += 1
        first = i
        while i < len(tokens) and is_amount(tokens[i]):
            i += 1
        has_currency = i < len(tokens) and lowered[i] in CURRENCY
        if i < len(tokens) and lowered[i] in UNITS:  # 'ዋጋ 40 CM ...' is a size
            i = start + 1
            continue
        if i > first and (first > start or has_currency):
            i += has_currency
            mark(labels, start, i, "PRICE")
        else:
            i = start + 1


def label_message(tokens, products) -> list:
    labels = ["O"] * len(tokens)
    for product in products:
        entity, text = ("PRICE", product[6:]) if product.startswith("PRICE:") else ("PRODUCT", product)
        if not mark_phrase(tokens, labels, text, entity):
            raise ValueError(f"span not found in message: {product!r}")
    for place in LOCATIONS:  # longest variants come first
        mark_phrase(tokens, labels, place, "LOC")
    mark_prices(tokens, labels)
    return labels


def read_products(path=PRODUCTS):
    """Yield (channel, message id, [product, ...]) from the annotation file."""
    channel = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("@"):
            channel = line.strip()
        elif line and not line.startswith("#"):
            message_id, _, spans = line.partition("\t")
            yield channel, int(message_id), [s.strip() for s in spans.split(" | ") if s.strip()]


def main():
    with open(MESSAGES, encoding="utf-8") as f:
        messages = {(r["chat"], r["id"]): r for r in map(json.loads, f)}
    count = 0
    with open(CONLL, "w", encoding="utf-8") as f:
        for channel, message_id, products in read_products():
            tokens = messages[channel, message_id]["tokens"]
            try:
                labels = label_message(tokens, products)
            except ValueError as error:
                print(f"{channel}/{message_id}: {error}")
                continue
            f.write(f"# {channel}/{message_id}\n" + to_conll(tokens, labels))
            count += 1
    print(f"Labelled {count} messages -> {CONLL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
