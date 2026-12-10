"""English transcript scoring and inference throughput metrics."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from math import isfinite

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer


def levenshtein_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Compute unit-cost edit distance using one row of dynamic programming state."""
    previous = list(range(len(hypothesis) + 1))
    for i, reference_token in enumerate(reference, start=1):
        current = [i]
        for j, hypothesis_token in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (reference_token != hypothesis_token),
                )
            )
        previous = current
    return previous[-1]


def normalize_english(
    text: str, spelling_mapping: Mapping[str, str] | None = None
) -> str:
    """Apply Whisper's English rules and an optional checkpoint spelling map."""
    return EnglishTextNormalizer(spelling_mapping or {})(text)


def word_error_counts(
    reference: str,
    hypothesis: str,
    *,
    normalize: Callable[[str], str] = normalize_english,
) -> tuple[int, int]:
    """Return edit distance and normalized reference word count."""
    reference_words = normalize(reference).split()
    hypothesis_words = normalize(hypothesis).split()
    return levenshtein_distance(reference_words, hypothesis_words), len(reference_words)


def word_error_rate(
    reference: str,
    hypothesis: str,
    *,
    normalize: Callable[[str], str] = normalize_english,
) -> float:
    """Return WER as a ratio, raising if the normalized reference is empty."""
    return aggregate_word_errors(
        [word_error_counts(reference, hypothesis, normalize=normalize)]
    )[2]


def aggregate_word_errors(counts: Iterable[tuple[int, int]]) -> tuple[int, int, float]:
    """Return total edits, total reference words, and corpus WER as a ratio."""
    total_errors = total_words = 0
    for errors, words in counts:
        if errors < 0 or words < 0:
            raise ValueError("Word and edit counts must be nonnegative")
        total_errors += errors
        total_words += words
    if not total_words:
        raise ValueError("WER requires at least one normalized reference word")
    return total_errors, total_words, total_errors / total_words


def real_time_factor(inference_time: float, audio_duration: float) -> float:
    """Return inference seconds per second of audio."""
    if not isfinite(audio_duration) or audio_duration <= 0:
        raise ValueError("Audio duration must be finite and positive")
    if not isfinite(inference_time) or inference_time < 0:
        raise ValueError("Inference time must be finite and nonnegative")
    return inference_time / audio_duration


def word_error_breakdown(
    reference: str,
    hypothesis: str,
    *,
    normalize: Callable[[str], str] = normalize_english,
) -> tuple[int, int, int, int]:
    """Return substitutions, deletions, insertions and normalized reference words.

    Equal-cost edits prefer substitution, then deletion, then insertion.
    """
    reference_words = normalize(reference).split()
    hypothesis_words = normalize(hypothesis).split()
    previous = [(0, 0, j) for j in range(len(hypothesis_words) + 1)]
    for i, reference_word in enumerate(reference_words, start=1):
        current = [(0, i, 0)]
        for j, hypothesis_word in enumerate(hypothesis_words, start=1):
            s, d, ins = previous[j - 1]
            if reference_word == hypothesis_word:
                current.append((s, d, ins))
                continue
            ds, dd, di = previous[j]
            ls, ld, li = current[j - 1]
            current.append(
                min((s + 1, d, ins), (ds, dd + 1, di), (ls, ld, li + 1), key=sum)
            )
        previous = current
    return *previous[-1], len(reference_words)
