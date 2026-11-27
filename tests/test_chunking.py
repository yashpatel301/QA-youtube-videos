import pytest

from tubeqa.ingest.chunking import chunk_segments, clean_text, parse_chunker
from tubeqa.ingest.transcripts import parse_subtitles, parse_video_id


def segs(n, step=10.0, dur=9.0):
    return [{"text": f"line {i}", "start": i * step, "duration": dur} for i in range(n)]


def test_parse_chunker():
    assert parse_chunker("time60_o15") == (60, 15)
    with pytest.raises(ValueError):
        parse_chunker("tokens500")
    with pytest.raises(ValueError):
        parse_chunker("time10_o10")


def test_windows_and_overlap():
    chunks = chunk_segments(segs(18), "time60_o15")  # segments at 0..170s
    # windows start at 0, 45, 90, 135
    assert [c["start_s"] for c in chunks] == [0, 50, 90, 140]
    assert chunks[0]["end_s"] == 59.0  # segment at 50 + 9
    # overlap: segment at 50s is in window 0 (0-60) and window 1 (45-105)
    assert "line 5" in chunks[0]["text"] and "line 5" in chunks[1]["text"]
    assert [c["idx"] for c in chunks] == [0, 1, 2, 3]


def test_strips_tags_and_empty_segments():
    data = [
        {"text": "[Music]", "start": 0, "duration": 2},
        {"text": "hello [Applause] world ♪♪", "start": 2, "duration": 2},
    ]
    chunks = chunk_segments(data)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "hello world"
    assert chunks[0]["start_s"] == 2
    assert clean_text("(music) intro") == "intro"


def test_empty_transcript():
    assert chunk_segments([]) == []
    assert chunk_segments([{"text": "[Music]", "start": 0, "duration": 5}]) == []


def test_parse_video_id():
    assert parse_video_id("aircAruvnKk") == "aircAruvnKk"
    assert parse_video_id("https://www.youtube.com/watch?v=aircAruvnKk&t=30s") == "aircAruvnKk"
    assert parse_video_id("https://youtu.be/aircAruvnKk") == "aircAruvnKk"
    assert parse_video_id("https://www.youtube.com/shorts/aircAruvnKk") == "aircAruvnKk"


def test_parse_srt_and_vtt():
    srt = "1\n00:00:01,000 --> 00:00:03,500\nHello <i>there</i>\n\n2\n00:01:02,000 --> 00:01:04,000\nSecond line\n"
    s = parse_subtitles(srt)
    assert s == [{"text": "Hello there", "start": 1.0, "duration": 2.5}, {"text": "Second line", "start": 62.0, "duration": 2.0}]
    vtt = "WEBVTT\n\n00:05.000 --> 00:07.000\nShort format\n\n00:07.000 --> 00:09.000\nShort format\n"
    v = parse_subtitles(vtt)
    assert len(v) == 1 and v[0]["start"] == 5.0
