import argparse
import numpy as np
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification, 
    Trainer, 
    TrainingArguments, 
    DataCollatorForTokenClassification
)
from datasets import Dataset

# --- 1. SETTINGS & LABELS ---
# Keep these at the top so they are easy to change later
LABEL_LIST = ["O", "B-PRODUCT", "I-PRODUCT", "B-PRICE", "I-PRICE", "B-LOC", "I-LOC"]
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}

# --- 2. THE CLEANER (Helper Function) ---
def load_conll_data(file_path):
    """Parses your ner_conll.txt into a format the AI understands."""
    data = {"tokens": [], "ner_tags": []}
    current_tokens, current_tags = [], []
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_tokens:
                    data["tokens"].append(current_tokens)
                    data["ner_tags"].append(current_tags)
                    current_tokens, current_tags = [], []
                continue
            
            parts = line.split()
            if len(parts) >= 2:
                current_tokens.append(parts[0])
                # Convert 'B-PRICE' to its number (e.g., 3)
                current_tags.append(LABEL2ID.get(parts[-1], 0)) 
    return data

# --- 3. THE ALIGNER (Helper Function) ---
def tokenize_and_align_labels(examples, tokenizer):
    """Syncs the labels with the tokens after the word is split into sub-words."""
    tokenized_inputs = tokenizer(
        examples["tokens"], truncation=True, is_split_into_words=True
    )
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100) # Ignore special tokens like [CLS]
            else:
                label_ids.append(label[word_idx])
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

import evaluate

try:
    metric = evaluate.load("seqeval")
except AttributeError:
    # Some versions require this specific import
    from evaluate import load
    metric = load("seqeval")

def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    # Remove ignored index -100 and convert to label names
    true_predictions = [
        [LABEL_LIST[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    true_labels = [
        [LABEL_LIST[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    results = metric.compute(predictions=true_predictions, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

# --- 4. THE MAIN ENGINE ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='Davlan/afro-xlmr-base')
    parser.add_argument('--data', type=str, default='data/processed/ner_conll.txt')
    parser.add_argument('--output', type=str, default='./models/amharic-ner-model')
    args = parser.parse_args()

    # 1. Load and Clean
    print(f"🧹 Cleaning and loading data from {args.data}...")
    raw_data = load_conll_data(args.data)
    dataset = Dataset.from_dict(raw_data)

    # 2. Tokenize & Initialize Model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenized_dataset = dataset.map(
        lambda x: tokenize_and_align_labels(x, tokenizer), 
        batched=True
    )

    model = AutoModelForTokenClassification.from_pretrained(
        args.model, 
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )

    # 3. Define Training Arguments
    # This is where we set the "speed" and "intensity" of learning
    training_args = TrainingArguments(
        output_dir=args.output,
        evaluation_strategy="epoch",      # Show metrics after every pass
        save_strategy="epoch",
        learning_rate=2e-5,               # Traditional "sweet spot" for fine-tuning
        per_device_train_batch_size=16,
        num_train_epochs=5,               # AI reads the data 5 times
        weight_decay=0.01,
        logging_steps=10,                 # Print updates every 10 steps
        load_best_model_at_end=True,
    )

    # 4. Data Collator (Handles padding messages to the same length)
    data_collator = DataCollatorForTokenClassification(tokenizer)

    # 5. Initialize the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        eval_dataset=tokenized_dataset,   # Using train as eval just to see scores (better to split later!)
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,  # Our scoreboard!
    )

    # 🚀 START THE TRAINING
    print("🚀 Training is starting. This might take some time...")
    trainer.train()

    # 💾 Save the final model beautifully
    trainer.save_model(args.output)
    print(f"✅ Training complete! Model saved to {args.output}")