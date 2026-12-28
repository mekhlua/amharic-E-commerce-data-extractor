from app.streamlit_app import highlight
from src.preprocessing import normalize_text, tokenize


def test_highlight_colours_entities_and_escapes_html():
    text = "<b>Pizza</b> Cutter\nዋጋ፦2,500ብር"
    tokens = tokenize(normalize_text(text))
    tags = ["I-PRICE" if t in ("2,500", "ብር") else "O" for t in tokens]
    page = highlight(text, tokens, tags)
    assert "&lt;b&gt;Pizza&lt;/b&gt; Cutter\nዋጋ" in page
    assert page.count("<mark") == 2


def test_highlight_keeps_words_past_the_model_limit():
    assert "three" in highlight("one two three", ["one", "two", "three"], ["O"])
