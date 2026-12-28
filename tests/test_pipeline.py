import pandas as pd

from src.extract import parse_price, to_entities
from src.labeling import CONLL, label_message, read_conll
from src.preprocessing import normalize_text, tokenize
from src.train import split_messages
from src.vendor_score import build_scorecard, pick_price
from src.web_scraper import parse_page, parse_views


def tokens(text):
    return tokenize(normalize_text(text))


def test_keeps_amharic_letters_and_splits_prices():
    assert tokens("መዚድ ፕላዛ ዋጋ፦3,700ብር") == ["መዚድ", "ፕላዛ", "ዋጋ", "3,700", "ብር"]
    assert tokens("@shop +251911223344 ት/ቤት።") == ["@shop", "+251911223344", "ት/ቤት"]


def test_price_rules():
    assert label_message(tokens("ዋጋ 1000 ብር"), []) == ["B-PRICE", "I-PRICE", "I-PRICE"]
    assert label_message(tokens("ዋጋ ብር"), []) == ["O", "O"]  # price left blank
    assert label_message(tokens("ዋጋ 40CM"), []) == ["O", "O", "O"]
    assert label_message(tokens("call 0911223344"), []) == ["O", "O"]


def test_label_products_and_locations():
    labels = label_message(tokens("Pizza Cutter አድራሻ ፒያሳ"), ["pizza cutter"])
    assert labels == ["B-PRODUCT", "I-PRODUCT", "O", "B-LOC"]


def test_views():
    assert [parse_views(v) for v in ("700", "1.62K", "2M", None)] == [700, 1620, 2_000_000, None]


def test_parse_page():
    html = """<div class="tgme_widget_message" data-post="shop/7">
      <div class="js-message_text">ዋጋ<br/>100 ብር</div><span class="tgme_widget_message_views">1.5K</span>
      <a class="tgme_widget_message_date"><time datetime="2026-01-01T00:00:00+00:00"></time></a></div>"""
    [post] = parse_page(html, "shop")
    assert (post["id"], post["text"], post["views"]) == (7, "ዋጋ\n100 ብር", 1500)


def test_split_has_no_overlap():
    messages = read_conll(CONLL)
    train, test = split_messages(messages)
    assert len(train) + len(test) == len(messages)
    assert not {m["name"] for m in train} & {m["name"] for m in test}
    _, held_out = split_messages(messages, "@gebeyaadama")
    assert {m["name"].split("/")[0] for m in held_out} == {"@gebeyaadama"}


def test_entities_and_price():
    assert to_entities(["a", "b", "c"], ["B-PRICE", "I-PRICE", "I-LOC"]) == [
        {"type": "PRICE", "text": "a b"}, {"type": "LOC", "text": "c"}]
    assert parse_price("ዋጋ 6,500 5,300 ብር") == 5300
    assert parse_price("ዋጋ") is None


def test_pick_price_skips_other_numbers():
    def pick(text, *prices):
        return pick_price([{"type": "PRICE", "text": p} for p in prices], tokens(text))

    assert pick("7000w ዋጋ፦ 9,500 ብር", "7000", "ዋጋ 9,500 ብር") == 9500
    assert pick("ዋጋ 750 g 13,500 ብር", "ዋጋ 750", "13,500") == 13500
    assert pick("ዋጋ 2 ፍሬ 550 ብር", "ዋጋ 2", "550 ብር") == 550
    assert pick("price:- 8999", "price 8999") == 8999
    assert pick("NIKE AIR FV3700-112", "3700") is None
    assert pick("ዋጋ 260 watt ዋጋ ብር", "ዋጋ 260") is None


def test_scorecard():
    dates = pd.to_datetime(["2026-01-01", "2026-01-15"] * 2, utc=True)
    posts = pd.DataFrame({"chat": ["a", "a", "b", "b"], "date": dates, "views": [100, 1, 50, 1],
                          "price": [10.0, 20.0, None, None], "product": ["x", "y", None, None]})
    table = build_scorecard(posts)
    assert table.loc["a", "lending_score"] == 100 and table.loc["b", "lending_score"] == 75
    assert table.loc["a", "prices_found"] == 2 and table.loc["b", "prices_found"] == 0
    assert build_scorecard(posts.iloc[:3]).loc["b", "days_since_last_post"] == 14
    assert table.loc["a", "avg_price"] == 15 and table.loc["a", "top_product"] == "x"


def test_inactive_vendor_loses_frequency_points():
    dates = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-05-01", "2026-06-01"], utc=True)
    posts = pd.DataFrame({"chat": ["quiet", "quiet", "active", "active"], "date": dates, "views": [100] * 4,
                          "price": [None] * 4, "product": [None] * 4})
    table = build_scorecard(posts)
    assert table.loc["quiet", "posts_per_week_90d"] == 0 and table.loc["quiet", "lending_score"] == 50
    assert table.loc["active", "lending_score"] == 100
