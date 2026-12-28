"""Explain why the model gave a word its label, using SHAP and LIME.

Both hide other words and watch how the label's probability changes.

    python -m src.interpret "ናይክ ጫማ ዋጋ 2,500 ብር አድራሻ ፒያሳ" --word 2,500
"""
import argparse

import numpy as np
import shap
from lime.lime_text import LimeTextExplainer

from .extract import DEFAULT_MODEL, Extractor
from .preprocessing import normalize_text, tokenize


def explain(extractor, text, word, samples=300):
    """Return (label, probability, [(word, shap value, lime weight), ...])."""
    tokens = tokenize(normalize_text(text))
    target = tokens.index(word)
    mask = extractor.tokenizer.mask_token
    probabilities = extractor.word_probabilities([tokens])[0][target]
    label_id = int(probabilities.argmax())

    def score_token_lists(token_lists):
        scores = []
        for start in range(0, len(token_lists), 32):
            for probs in extractor.word_probabilities(token_lists[start:start + 32]):
                scores.append(float(probs[target, label_id]))
        return np.array(scores)

    def score_masks(masks):  # 1 keeps a word, 0 hides it
        return score_token_lists([[t if keep else mask for t, keep in zip(tokens, row)] for row in masks])

    explainer = shap.explainers.Permutation(score_masks, np.zeros((1, len(tokens))), seed=0)
    shap_values = explainer(np.ones((1, len(tokens))), max_evals=max(samples, 2 * len(tokens) + 1)).values[0]

    def score_texts(texts):
        p = score_token_lists([t.split() for t in texts])
        return np.column_stack([1 - p, p])

    lime = LimeTextExplainer(split_expression=r"\s+", bow=False, mask_string=mask, random_state=0)
    explanation = lime.explain_instance(
        " ".join(tokens), score_texts, labels=[1], num_features=len(tokens), num_samples=samples
    )
    lime_weights = dict(explanation.as_map()[1])
    rows = [(t, float(shap_values[i]), float(lime_weights.get(i, 0))) for i, t in enumerate(tokens)]
    return extractor.model.config.id2label[label_id], float(probabilities[label_id]), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--word", required=True, help="the word whose label to explain")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    label, probability, rows = explain(Extractor(args.model), args.text, args.word)
    print(f"{args.word} -> {label} ({probability:.2f})\n{'word':20}{'SHAP':>8}{'LIME':>8}")
    for word, s, l in sorted(rows, key=lambda r: -abs(r[1]))[:args.top]:
        print(f"{word:20}{s:8.3f}{l:8.3f}")


if __name__ == "__main__":
    main()
