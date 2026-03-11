"""Helpers for converting messages to CoNLL format."""

def to_conll(tokens: list, labels: list) -> str:
    """Return a CoNLL-formatted string for one sentence."""
    lines = []
    for tok, lab in zip(tokens, labels):
        lines.append(f"{tok} {lab}")
    return "\n".join(lines) + "\n\n"


if __name__ == '__main__':
    tokens = ["የሚሸጥ", "ስለ", "ቤት"]
    labels = ["O", "O", "B-LOC"]
    print(to_conll(tokens, labels))
