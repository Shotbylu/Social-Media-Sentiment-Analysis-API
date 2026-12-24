from app.model import classify, clean


def test_clean_masks_mentions_and_links():
    assert clean("hi @ada.bsky.social see https://x.com/a me@b.com") == "hi @user see http me@b.com"


def test_real_model_reads_obvious_sentiment():
    """Downloads the model on first run."""
    texts = ["I love this, best day ever!", "This is awful, I hate it", "word " * 2000]
    good, bad, long = classify(texts)
    assert max(good, key=good.get) == "positive"
    assert max(bad, key=bad.get) == "negative"
    assert abs(sum(long.values()) - 1) < 1e-6
