import pytest

from speech_selection.metrics import (
    aggregate_word_errors,
    levenshtein_distance,
    normalize_english,
    real_time_factor,
    word_error_counts,
    word_error_rate,
)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "edits"),
    [
        ("", "", 0),
        ("", "word", 1),
        ("word", "", 1),
        ("a b c", "a b c", 0),
        ("a b c", "a x c", 1),
        ("a b c", "a c", 1),
        ("a b c", "a x b c", 1),
        ("a b c", "b c d", 2),
        ("a b", "c d e", 3),
        ("a a b", "a b b", 1),
    ],
)
def test_levenshtein_distance(reference, hypothesis, edits):
    assert levenshtein_distance(reference.split(), hypothesis.split()) == edits


@pytest.mark.parametrize(
    ("text", "normalized"),
    [
        ("CHAPTER SIXTEEN", "chapter 16"),
        ("I have twenty-five dollars.", "i have $25"),
        ("I'm going to the store.", "i am going to the store"),
        ("Hello, WORLD!", "hello world"),
    ],
)
def test_whisper_normalization(text, normalized):
    assert normalize_english(text) == normalized


def test_checkpoint_spelling_map():
    assert normalize_english("The COLOUR.", {"colour": "color"}) == "the color"


def test_word_error_counts_and_rate():
    assert word_error_rate("CHAPTER SIXTEEN", "Chapter 16.") == 0
    assert word_error_rate("cat dog", "apple banana orange") == 1.5
    assert word_error_rate("I love music", "") == 1.0
    assert word_error_counts("[noise]", "hello there") == (2, 0)
    with pytest.raises(ValueError, match="reference word"):
        word_error_rate("[noise]", "hello there")


def test_corpus_wer_weights_by_reference_length_and_keeps_insertions():
    assert aggregate_word_errors(iter([(1, 1), (0, 9), (2, 0)])) == (3, 10, 0.3)


@pytest.mark.parametrize("counts", [[], [(2, 0)], [(-1, 1)], [(1, -1)]])
def test_corpus_wer_rejects_invalid_totals(counts):
    with pytest.raises(ValueError):
        aggregate_word_errors(counts)


def test_real_time_factor():
    assert real_time_factor(2, 10) == 0.2
    assert real_time_factor(0, 1) == 0


@pytest.mark.parametrize(
    ("elapsed", "duration"),
    [(2, 0), (2, -1), (-1, 2), (float("nan"), 2), (2, float("inf"))],
)
def test_real_time_factor_rejects_invalid_times(elapsed, duration):
    with pytest.raises(ValueError):
        real_time_factor(elapsed, duration)
