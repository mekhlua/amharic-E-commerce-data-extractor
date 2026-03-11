# Amharic E-commerce Data Extractor

This repository is meant to support the development of a data ingestion and
NER pipeline for Amharic e-commerce Telegram channels. The project is broken
into several tasks corresponding to the lab assignment:

1. **Data Ingestion & Preprocessing**
2. **Labeling in CoNLL Format**
3. **Fine-tuning NER Model**
4. **Model Comparison & Selection**
5. **Model Interpretability**
6. **Vendor Scorecard and Analytics**

---

## Project Structure (suggested)

```
.
├── data/                   # raw and processed data files
│   ├── raw/                # scraped messages
│   └── processed/          # cleaned/preprocessed dataset
├── notebooks/              # jupyter notebooks for experiments
│   ├── 01-labeling.ipynb
│   ├── 02-training.ipynb
│   └── 03-analysis.ipynb
├── src/                    # Python source code
│   ├── telegram_scraper.py # scraping/ingestion code
│   ├── preprocessing.py    # text preprocessing utilities
│   ├── labeling.py         # CoNLL conversion tools
│   ├── train.py            # training script using HuggingFace
│   ├── evaluate.py         # evaluation/comparison logic
│   ├── interpret.py        # SHAP/LIME utilities
│   └── vendor_score.py     # vendor analytics engine
├── requirements.txt        # Python dependencies
└── README.md
```

## Quick Start

1. **Set up Python environment** (e.g. `python -m venv .venv` and activate)
2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```
3. Follow the task instructions in respective notebooks or scripts.  For example, to start ingestion run:

   ```sh
   python -m src.telegram_scraper
   ```

   Raw messages will appear in `data/raw/messages.jsonl` and preprocessed
   records (with normalized text and tokens) will be written to
   `data/preprocessed/messages.jsonl`.

## Task Guidance

Each task in the user request corresponds to a section below:

### Task 1: Data Ingestion and Preprocessing
- Identify at least five Ethiopian e-commerce Telegram channels, e.g. channels
  selling electronics, clothing, etc.
- Use a library such as `telethon` to connect, scrape messages (text, images,
  documents) in real time or via history fetch.
- Implement ingestion code in `src/telegram_scraper.py` and store raw data in
  `data/raw/` with metadata (sender, timestamp, views, etc.).
- Preprocess text by tokenizing, normalizing Amharic text, handling diacritics,
  using `src/preprocessing.py`.

### Task 2: Label a Subset in CoNLL Format
- Select 30–50 messages from the raw dataset and manually label tokens.
- Use `src/labeling.py` or a notebook to convert messages to CoNLL format.
- Save the resulting `.txt` file under `data/processed/`.

### Task 3: Fine-Tune NER Model
- Use a GPU environment (Google Colab or local GPU).
- Install libraries: `transformers`, `datasets`, `torch`, etc.
- Load CoNLL data via `datasets` or a pandas parser.
- Tokenize using XLM-Roberta or another multilingual model; align labels.
- Train with `transformers.Trainer` in `src/train.py`; save model weights.

### Task 4: Model Comparison & Selection
- Repeat fine-tuning for additional models (DistilBERT, mBERT) in separate
  training runs.
- Evaluate on validation set; compare metrics (accuracy/F1), speed, size.
- Choose best model based on these criteria and record results in a report.

### Task 5: Model Interpretability
- Use SHAP/LIME to explain predictions on sample sentences.
- Create `src/interpret.py` with functions to generate explanations and plots.
- Document difficult cases and insights in `notebooks/03-analysis.ipynb`.

### Task 6: Vendor Scorecard for Micro-Lending
- Build logic in `src/vendor_score.py` to compute metrics for each vendor
  (posting frequency, average views, top post, average price, lending score).
- Generate a summary table and export to a report or CSV.

---

Start by creating the `requirements.txt` and skeleton files; then fill in the
code according to the guidance above.