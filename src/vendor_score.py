"""Vendor scorecard for micro-lending.

    python -m src.vendor_score

The lending score is 0-100: half average views, half posting frequency over the
last 90 days, each relative to the best vendor in the table. It ranks activity on Telegram; it says
nothing about sales or repayment.
"""
import argparse

import pandas as pd

from .extract import DEFAULT_MODEL, Extractor, parse_price
from .labeling import CURRENCY, PRICE_WORDS, UNITS, is_amount
from .web_scraper import PREPROCESSED_FILE, ROOT

SETTLE_DAYS = 3  # newer posts are still collecting views, so they'd lower the average
RECENT_DAYS = 90  # posting frequency only counts these, so vendors that stop posting drop
MIN_PRICE = 100  # birr; smaller numbers have been quantities, as in 'ዋጋ 2 ፍሬ 550 ብር'


def first_text(entities, kind):
    return next((e["text"] for e in entities if e["type"] == kind), None)


def pick_price(entities, tokens):
    """Return the first believable price the model found, or None.

    The model sometimes tags watts, sizes or shoe codes. An amount counts only if a
    currency follows it in the message or, failing that, its entity has a price word.
    """
    lowered = [t.lower() for t in tokens]
    fallback = None
    for entity in entities:
        words = entity["text"].lower().split()
        amounts = [w for w in words if is_amount(w) and parse_price(w) >= MIN_PRICE]
        if entity["type"] != "PRICE" or not amounts:
            continue
        amount = amounts[-1]  # the last one wins, as in parse_price
        following = {after for word, after in zip(lowered, lowered[1:]) if word == amount}
        if following & CURRENCY:
            return parse_price(amount)
        if fallback is None and PRICE_WORDS & set(words) and not following & UNITS:
            fallback = parse_price(amount)
    return fallback


def vendor_metrics(posts: pd.DataFrame, now=None) -> dict:
    """Compute metrics from one vendor's posts (date, views, price, product)."""
    now = now or posts["date"].max()
    recent = posts[posts["date"] > now - pd.Timedelta(days=RECENT_DAYS)]
    # a vendor whose history is shorter than the window is judged on the days we have
    days = min((now - posts["date"].min()).total_seconds() / 86400, RECENT_DAYS)
    weeks = max(days / 7, 1)
    settled = posts[posts["date"] <= now - pd.Timedelta(days=SETTLE_DAYS)]
    settled = settled if len(settled) else posts
    top = settled.loc[settled["views"].idxmax()]
    # reposts would count the same product's price many times
    prices = posts.dropna(subset=["price"]).drop_duplicates(["product", "price"])["price"]
    return {
        "posts": len(posts),
        "posts_per_week_90d": len(recent) / weeks,
        "days_since_last_post": (now - posts["date"].max()).days,
        "avg_views": settled["views"].mean(),
        "prices_found": len(prices),
        "avg_price": prices.mean(),
        "median_price": prices.median(),
        "top_views": int(top["views"]),
        "top_product": top["product"],
        "top_price": top["price"],
    }


def lending_scores(table: pd.DataFrame) -> pd.Series:
    views = table["avg_views"] / table["avg_views"].max()
    frequency = table["posts_per_week_90d"] / table["posts_per_week_90d"].max()
    return 100 * (0.5 * views + 0.5 * frequency)


def build_scorecard(posts: pd.DataFrame) -> pd.DataFrame:
    now = posts["date"].max()
    table = pd.DataFrame({name: vendor_metrics(group, now) for name, group in posts.groupby("chat")}).T
    numeric = [c for c in table.columns if c != "top_product"]
    table[numeric] = table[numeric].apply(pd.to_numeric)
    table["lending_score"] = lending_scores(table)
    return table.sort_values("lending_score", ascending=False).round(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", default=str(ROOT / "results" / "vendor_scorecard.csv"))
    args = parser.parse_args()

    posts = pd.read_json(PREPROCESSED_FILE, lines=True)
    posts["date"] = pd.to_datetime(posts["date"], utc=True)
    unique = {tuple(t) for t in posts["tokens"]}  # reposts only need one pass
    unique = sorted(unique)
    entities = dict(zip(unique, Extractor(args.model).extract_tokens([list(t) for t in unique])))
    found = [entities[tuple(t)] for t in posts["tokens"]]
    posts["product"] = [first_text(e, "PRODUCT") for e in found]
    posts["price"] = [pick_price(e, t) for e, t in zip(found, posts["tokens"])]
    posts["price"] = pd.to_numeric(posts["price"])

    table = build_scorecard(posts)
    table.to_csv(args.output, index_label="vendor")
    print(table.to_string())


if __name__ == "__main__":
    main()
