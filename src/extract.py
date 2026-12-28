"""Extract products, prices and locations from text with a trained model.

    python -m src.extract "ናይክ ጫማ ዋጋ 2,500 ብር አድራሻ ፒያሳ"
"""
import argparse
import re

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .preprocessing import normalize_text, tokenize
from .train import MAX_LENGTH

DEFAULT_MODEL = "models/best"


def to_entities(tokens, tags) -> list:
    """Group BIO tags into [{'type', 'text'}]; a stray I- tag starts a new entity."""
    entities = []
    previous = "O"
    for token, tag in zip(tokens, tags):
        if tag != "O":
            kind = tag[2:]
            if tag.startswith("I-") and previous != "O" and previous[2:] == kind:
                entities[-1]["text"] += f" {token}"
            else:
                entities.append({"type": kind, "text": token})
        previous = tag
    return entities


def parse_price(text):
    """Return the amount in a price entity; the last one wins ('ዋጋ 6,500 5,300 ብር')."""
    amounts = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", text)]
    return amounts[-1] if amounts else None


class Extractor:
    def __init__(self, path=DEFAULT_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForTokenClassification.from_pretrained(path).eval()

    @torch.inference_mode()
    def word_probabilities(self, token_lists) -> list:
        """Return one (words x labels) tensor per message, from each word's first piece."""
        batch = self.tokenizer(
            token_lists, is_split_into_words=True, truncation=True,
            max_length=MAX_LENGTH, padding=True, return_tensors="pt",
        )
        probabilities = self.model(**batch).logits.softmax(-1)
        results = []
        for i in range(len(token_lists)):
            first, previous = [], None
            for position, word in enumerate(batch.word_ids(i)):
                if word is not None and word != previous:
                    first.append(position)
                previous = word
            results.append(probabilities[i, first])
        return results

    def extract_tokens(self, token_lists, batch_size=16) -> list:
        """Return the entities of each tokenized message, in the original order."""
        order = sorted(range(len(token_lists)), key=lambda i: len(token_lists[i]))
        results = [[] for _ in token_lists]
        order = [i for i in order if token_lists[i]]
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            for i, probs in zip(ids, self.word_probabilities([token_lists[i] for i in ids])):
                tags = [self.model.config.id2label[j] for j in probs.argmax(-1).tolist()]
                results[i] = to_entities(token_lists[i], tags)
        return results

    def extract(self, text) -> list:
        return self.extract_tokens([tokenize(normalize_text(text))])[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    for entity in Extractor(args.model).extract(args.text):
        print(f"{entity['type']:8} {entity['text']}")
