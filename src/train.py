"""Training script using HuggingFace Transformers."""
import argparse
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer, TrainingArguments
from datasets import load_dataset, ClassLabel, Sequence
import numpy as np

# placeholder functions for loading and preprocessing the CoNLL data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='xlm-roberta-base')
    parser.add_argument('--data', type=str, default='data/processed/ner_conll.txt')
    parser.add_argument('--output', type=str, default='models/')
    args = parser.parse_args()

    # load, tokenize, align labels, training, etc.
    print('Training script not yet implemented.')


if __name__ == '__main__':
    main()
