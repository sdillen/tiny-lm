import pytest
from tokenizer import BPETokenizer


@pytest.fixture
def trained_tokenizer():
    tokenizer = BPETokenizer()
    tokenizer.train("low low low lower lower lower newest newest", 2500)
    return tokenizer

# Korrektheit


def test_roundtrip_trained_text(trained_tokenizer):
    text = "low lower newest"
    assert trained_tokenizer.decode(trained_tokenizer.encode(text)) == text


def test_roundtrip_unknown_text(trained_tokenizer):
    text = "hello world"
    assert trained_tokenizer.decode(trained_tokenizer.encode(text)) == text


def test_known_word_is_single_token(trained_tokenizer):
    ids = trained_tokenizer.encode("low")
    assert ids == [[trained_tokenizer.vocab["low"]]]

# Robustheit


def test_empty_string(trained_tokenizer):
    assert trained_tokenizer.decode(trained_tokenizer.encode("")) == ""


def test_single_char(trained_tokenizer):
    assert trained_tokenizer.decode(trained_tokenizer.encode("l")) == "l"

# Internes Verhalten


def test_vocab_grows_with_merges(trained_tokenizer):
    initial_chars = len([c for c in trained_tokenizer.vocab if len(c) == 1])
    assert len(trained_tokenizer.vocab) > initial_chars


def test_merge_order_preserved(trained_tokenizer):
    merges = trained_tokenizer.merges
    assert merges[0] == ("l", "o")  # häufigstes Paar zuerst


def test_save_load_roundtrip(trained_tokenizer, tmp_path):
    trained_tokenizer.save(str(tmp_path) + "/")
    new_tokenizer = BPETokenizer()
    new_tokenizer.load(str(tmp_path) + "/")
    text = "low lower newest"
    assert new_tokenizer.decode(new_tokenizer.encode(text)) == text
