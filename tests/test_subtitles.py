import pytest

from whisper.utils import WriteSRT, WriteVTT


@pytest.mark.parametrize("writer", [WriteVTT, WriteSRT])
def test_highlights_do_not_insert_gaps_between_overlapping_words(writer):
    writer = writer(".")
    words = [
        {"word": " One", "start": 0.0, "end": 1.0},
        {"word": " two", "start": 0.5, "end": 0.8},
        {"word": " three", "start": 1.0, "end": 1.5},
    ]
    result = {"segments": [{"start": 0.0, "end": 1.5, "words": words}]}
    cues = list(writer.iterate_result(result, highlight_words=True))
    ts = writer.format_timestamp
    assert cues == [
        (ts(0.0), ts(1.0), "<u>One</u> two three"),
        (ts(0.5), ts(0.8), "One <u>two</u> three"),
        (ts(1.0), ts(1.5), "One two <u>three</u>"),
    ]


@pytest.mark.parametrize("writer", [WriteVTT, WriteSRT])
@pytest.mark.parametrize("middle_end", [3599.9, 3600.0, 3600.0001])
def test_highlights_preserve_real_gaps_and_skip_empty_intervals(writer, middle_end):
    writer = writer(".")
    words = [
        {"word": " One", "start": 3599.0, "end": 3599.5},
        {"word": " two", "start": 3600.0, "end": middle_end},
        {"word": " three", "start": 3600.0001, "end": 3601.0},
    ]
    result = {"segments": [{"start": 3599.0, "end": 3601.0, "words": words}]}
    cues = list(writer.iterate_result(result, highlight_words=True))
    ts = writer.format_timestamp
    assert cues == [
        (ts(3599.0), ts(3599.5), "<u>One</u> two three"),
        (ts(3599.5), ts(3600.0), "One two three"),
        (ts(3600.0), ts(3601.0), "One two <u>three</u>"),
    ]


@pytest.mark.parametrize("writer", [WriteVTT, WriteSRT])
def test_invalid_highlights_do_not_start_or_split_gaps(writer):
    writer = writer(".")
    words = [
        {"word": " One", "start": 2.0, "end": 1.0},
        {"word": " two", "start": 3.0, "end": 4.0},
        {"word": " three", "start": 4.5, "end": 4.5},
        {"word": " four", "start": 5.0, "end": 6.0},
    ]
    result = {"segments": [{"start": 2.0, "end": 6.0, "words": words}]}
    cues = list(writer.iterate_result(result, highlight_words=True))
    ts = writer.format_timestamp
    assert cues == [
        (ts(3.0), ts(4.0), "One <u>two</u> three four"),
        (ts(4.0), ts(5.0), "One two three four"),
        (ts(5.0), ts(6.0), "One two three <u>four</u>"),
    ]
