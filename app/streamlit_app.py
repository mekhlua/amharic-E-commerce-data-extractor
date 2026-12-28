"""Demo page. Run with: streamlit run app/streamlit_app.py"""
import html
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.extract import Extractor, to_entities  # noqa: E402
from src.preprocessing import normalize_text, tokenize  # noqa: E402
from src.vendor_score import pick_price  # noqa: E402

MODEL = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "best"))
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://github.com/mekhlua/amharic-E-commerce-data-extractor/releases/download/v1.0/best-model.zip",
)
KINDS = {"PRODUCT": ("Product", "#2563eb"), "PRICE": ("Price", "#15803d"), "LOC": ("Location", "#b45309")}
EXAMPLES = {  # made up for this page, so no shop's phone number is shown
    "Coffee grinder": "የቡና መፍጫ ማሽን\nበኤሌክትሪክ የሚሰራ\nዋጋ፦ 2,800 ብር\nአድራሻ፦ መገናኛ መሰረት ደፋር ህንፃ",
    "Running shoes": "Nike Air Max\nSize 40, 41, 42, 43\nPrice 4500 birr\nአድራሻ ፒያሳ",
    "Baby carrier": "የህፃናት ማቀፊያ\nለመጠቀም ምቹ የሆነ\nዋጋ 1500\nውስን ፍሬ ነው ያለው",
}


def download_model():
    """Fetch the trained model, which is too large for git, into the MODEL folder."""
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    # unpack next to the final folder, so a broken download never looks like a finished model
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as folder:
        archive = Path(folder) / "model.zip"
        with requests.get(MODEL_URL, stream=True, timeout=60) as response, archive.open("wb") as file:
            response.raise_for_status()
            shutil.copyfileobj(response.raw, file, 1024 * 1024)
        with zipfile.ZipFile(archive) as contents:
            contents.extractall(Path(folder) / "model")
        (Path(folder) / "model").rename(MODEL)


@st.cache_resource(show_spinner="Loading the model. The first time can take a few minutes.")
def load_model():
    if not MODEL.exists():
        download_model()
    return Extractor(str(MODEL))


def tag_words(extractor, text):
    """Return the words of the text and the tag the model gave each one."""
    tokens = tokenize(normalize_text(text))
    if not tokens:
        return [], []
    probabilities = extractor.word_probabilities([tokens])[0]
    return tokens, [extractor.model.config.id2label[i] for i in probabilities.argmax(-1).tolist()]


def highlight(text, tokens, tags):
    """Return the text as HTML with each product, price and location in colour."""
    text = "\n".join(normalize_text(line) for line in text.strip().splitlines())
    parts, position = [], 0
    for token, tag in zip(tokens, tags):
        start = text.index(token, position)
        parts.append(html.escape(text[position:start]))
        position = start + len(token)
        word = html.escape(token)
        if tag != "O":
            name, color = KINDS[tag[2:]]
            word = (f'<mark title="{name}" style="background:{color};color:white;'
                    f'padding:1px 5px;border-radius:4px">{word}</mark>')
        parts.append(word)
    parts.append(html.escape(text[position:]))
    return f'<div style="white-space:pre-wrap;overflow-wrap:anywhere;line-height:2">{"".join(parts)}</div>'


def try_it():
    def use_example():
        if st.session_state.example:
            st.session_state.post = EXAMPLES[st.session_state.example]

    st.session_state.setdefault("post", EXAMPLES["Coffee grinder"])
    st.pills("Examples", list(EXAMPLES), key="example", on_change=use_example)
    text = st.text_area("Shop post in Amharic or English", key="post", height=170, max_chars=2000)
    st.button("Find product, price and location", type="primary")
    if not text.strip():
        st.info("Paste a post or pick an example.")
        return
    try:
        extractor = load_model()
    except (OSError, zipfile.BadZipFile):  # requests' errors are OSErrors too
        st.error("The trained model could not be loaded. Please reload the page to try again.")
        return

    tokens, tags = tag_words(extractor, text)
    entities = to_entities(tokens, tags)
    for column, (kind, (name, _)) in zip(st.columns(3), KINDS.items()):
        found = list(dict.fromkeys(e["text"] for e in entities if e["type"] == kind))
        price = pick_price(entities, tokens) if kind == "PRICE" else None
        with column.container(border=True):
            st.caption(name)
            st.text(f"{price:,} birr" if price else "\n".join(found) or "Not found")
    st.html(highlight(text, tokens, tags))
    if len(tags) < len(tokens):
        st.warning(f"This post is long, so only the first {len(tags)} of {len(tokens)} words were read.")
    st.caption("Blue is a product, green is a price and orange is a location. The model makes mistakes, "
               "most often about where a product name ends.")


def scorecard():
    table = pd.read_csv(ROOT / "results" / "vendor_scorecard.csv").round({"avg_views": 0})
    st.write("Five Telegram shops ranked by how active they are, from 500 posts each collected on 28 December 2026.")
    st.dataframe(
        table[["vendor", "lending_score", "posts_per_week_90d", "avg_views", "median_price", "days_since_last_post"]],
        hide_index=True, width="stretch", column_config={
            "vendor": "Shop",
            "lending_score": st.column_config.ProgressColumn("Score", format="%.1f", min_value=0, max_value=100),
            "posts_per_week_90d": st.column_config.NumberColumn("Posts/week", format="%.1f"),
            "avg_views": st.column_config.NumberColumn("Avg. views", format="localized"),
            "median_price": st.column_config.NumberColumn("Median birr", format="localized"),
            "days_since_last_post": "Days quiet",
        })
    st.write("The score is half average views and half posts per week over the last 90 days, each compared with "
             "the best shop. Median birr is the middle price found in its posts, and None means no prices were found. "
             "Days quiet is the time since its last post.")
    st.warning("This measures activity on Telegram, not sales or ability to repay. It cannot decide a loan alone.")


def model_results():
    runs = pd.read_json(ROOT / "results" / "metrics_colab.jsonl", lines=True)
    runs["model"] = runs["model"].str.split("/").str[-1]
    scores = runs.pivot_table(index="model", columns="test", values="f1")
    scores = scores.sort_values("@gebeyaadama", ascending=False).reset_index()
    bar = lambda title: st.column_config.ProgressColumn(title, format="%.3f", min_value=0, max_value=1)
    st.write("Four models trained on the same 159 posts. F1 goes from 0 to 1, and higher is better.")
    st.dataframe(scores[["model", "@gebeyaadama", "random 20%"]], hide_index=True, width="stretch", column_config={
        "model": "Model", "@gebeyaadama": bar("Shop it never saw"), "random 20%": bar("Random posts")})
    st.write("**The unseen shop is the honest test.** Each shop repeats its own address and layout, so on random posts "
             "a model can partly score well by remembering them.")
    st.caption("Each score is the average of three training runs, tested on 40 posts.")


def main():
    st.set_page_config(page_title="Amharic Shop Post Reader", layout="centered")
    st.title("What is this shop selling?")
    st.write("Finds the product, price and location in Amharic and English posts from Ethiopian Telegram shops.")
    first, second, third = st.tabs(["Try it", "Shop scorecard", "Model results"])
    with second:
        scorecard()
    with third:
        model_results()
    with first:  # last, so the other tabs show while the model loads
        try_it()


if __name__ == "__main__":
    main()
