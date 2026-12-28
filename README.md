# Amharic E-commerce Data Extractor

Finds **products, prices and locations** in Amharic and English posts from Ethiopian Telegram shops, then uses them to
build a vendor scorecard for micro-lending. Built for the 10 Academy (Tenx) week 4 challenge.

**[Try the live demo](https://amharic-shop-reader.streamlit.app)** (the first visit after a quiet period can take a few minutes)

```
$ python -m src.extract "ናይክ ጫማ ዋጋ 2,500 ብር አድራሻ ፒያሳ"
```

## Results

F1 scores (1.0 is perfect) with 159 training posts and 40 test posts. Each score is the average of three runs with
different random seeds, with the lowest and highest in brackets:

| Model | Parameters | Random 20% of posts | A shop it never saw | Words it cannot read* |
|---|---|---|---|---|
| **afro-xlmr-base** | 277M | **0.907 (0.906–0.908)** | **0.478 (0.437–0.532)** | 0% |
| bert-base-multilingual | 177M | 0.792 (0.778–0.808) | 0.340 (0.330–0.352) | 78% |
| bert-small-amharic | 28M | 0.837 (0.825–0.844) | 0.290 (0.275–0.315) | 0% |
| distilbert-multilingual | 135M | 0.774 (0.766–0.781) | 0.229 (0.194–0.255) | 78% |

\* Words in the unseen shop's posts containing characters the model's vocabulary does not cover. The two multilingual BERT
models were not built for Amharic script, which likely explains why they trail the much smaller bert-small-amharic on random posts.

**afro-xlmr-base is the best on both tests.** The unseen-shop column is the honest one: each shop repeats its own address
and layout, so a random split lets the model memorise them. There, afro-xlmr-base finds most prices (0.882) but is
weaker on products (0.471) and locations (0.278).

**Vendor scorecard** (500 posts per shop, collected 28 December 2026, prices extracted with afro-xlmr-base):

| Shop | Lending score | Posts per week, last 90 days | Average views | Median price (birr) | Days since last post |
|---|---|---|---|---|---|
| ZemenExpress | 57.4 | 18.0 | 3,836 | 1,800 | 0 |
| ethio_brand_collection | 50.9 | 0.3 | 25,809 | 4,000 | 72 |
| Shewabrand | 33.3 | 5.3 | 9,603 | none posted | 0 |
| gebeyaadama | 33.2 | 10.6 | 1,920 | 1,900 | 2 |
| forfreemarket | 22.1 | 3.0 | 7,032 | 2,500 | 5 |

The score is half average views and half posting frequency, each relative to the best shop. It measures activity on
Telegram, not sales or ability to repay, so it cannot decide a loan alone.

## How it works

1. **Collect** (`src/web_scraper.py`): reads the public web previews of 5 channels. No API key or login.
2. **Clean** (`src/preprocessing.py`): unifies Amharic characters and splits text into words, e.g. `3700ብር` → `3700`, `ብር`.
3. **Label** (`src/labeling.py`): 199 posts in CoNLL format. Product names are listed in `annotations/products.tsv`;
   prices and locations are found by rules.
4. **Train and compare** (`src/train.py`): fine-tunes a transformer and tests it on random posts or on a whole unseen shop.
5. **Explain** (`src/interpret.py`): SHAP and LIME show which words led to a label.
6. **Score vendors** (`src/vendor_score.py`): extracts prices from every post and ranks the shops.
7. **Demo page** (`app/streamlit_app.py`): paste a post and see what the model finds, plus the scorecard and model scores.

The mistakes, explanations and limits are in [`notebooks/03-analysis.ipynb`](notebooks/03-analysis.ipynb).

## Run it

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.web_scraper --limit 500      # collect (new posts will differ from the ones used here)
python -m src.train --model rasyosef/bert-small-amharic --lr 1e-4 --epochs 12 --output models/best
python -m src.train --model rasyosef/bert-small-amharic --lr 1e-4 --epochs 12 --holdout-channel @gebeyaadama
python -m src.interpret "ናይክ ጫማ ዋጋ 2,500 ብር አድራሻ ፒያሳ" --word 2,500
python -m src.vendor_score
streamlit run app/streamlit_app.py        # demo page
python -m pytest
```

These commands train bert-small-amharic, which works without a GPU. The results above use afro-xlmr-base: train it with
`notebooks/colab_training.ipynb` on a free Colab GPU and unzip the `best-model.zip` it downloads into `models/best`.
If `models/best` is missing, the demo page downloads the trained model (about 1 GB) from this repository's releases.

The labelled posts are in the repository, so training works without collecting anything. Rebuilding the labels with
`python -m src.labeling` needs the original posts, which are not included. Trained models are too large for git.
`src/telegram_scraper.py` is an alternative for live messages and media; it needs `TELEGRAM_API_ID` and
`TELEGRAM_API_HASH` as environment variables.

## Limits

- The dataset is small, so scores can move by chance.
- Product labels were drafted and corrected with an AI assistant (Claude), and have not been checked independently post by post.
- Price and location labels come from rules, so those scores partly measure how well the model copies the rules.
- Notebooks `01-labeling` and `02-training` are early drafts, replaced by `src/labeling.py` and `src/train.py`.
