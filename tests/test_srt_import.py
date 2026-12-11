"""Fork, chantier 3: a corrected .srt goes back on the clip without re-running
transcription, selection or reframing."""
import asyncio
import json
import os

import pytest

import subtitles
from subtitles import parse_srt, srt_to_caption_words

SRT = """﻿1
00:00:00,000 --> 00:00:01,000
Bonjour le monde

2
00:00:01,200 --> 00:00:02,000
ça va ?
"""

ORIGINAL = [  # clip-relative, as Whisper heard it
    {"word": " Bonjour", "start": 0.0, "end": 0.3},
    {"word": " le", "start": 0.35, "end": 0.5},
    {"word": " mont", "start": 0.55, "end": 0.95},
    {"word": " sa", "start": 1.2, "end": 1.5},
    {"word": " va", "start": 1.55, "end": 1.9},
]


@pytest.fixture(autouse=True)
def _no_offset(monkeypatch):
    monkeypatch.delenv("CAPTION_OFFSET_SECONDS", raising=False)


def test_parse_tolerates_editor_damage():
    text = "1\r\n00:00:01.5 --> 00:00:02,000\r\n<i>Salut</i>\r\ntoi\r\n\r\n\r\n" \
           "00:00:00,000 --> 00:00:01,000\r\nAvant\r\n\r\n3\n00:00:03,000 --> 00:00:04,000\n\n"
    cues = parse_srt(text)
    assert [c["text"] for c in cues] == ["Avant", "Salut toi"]  # sorted, tags gone, empty cue dropped
    assert cues[1]["start"] == 1.5


def test_parse_rejects_a_non_subtitle_file():
    with pytest.raises(ValueError):
        parse_srt("juste du texte")


def test_same_word_count_keeps_whisper_timing():
    words = srt_to_caption_words(parse_srt(SRT), ORIGINAL)
    assert [w["word"] for w in words] == [" Bonjour", " le", " monde", " ça", " va", " ?"]
    # cue 1 has 3 tokens and 3 original words: timings kept
    assert (words[2]["start"], words[2]["end"]) == (0.55, 0.95)


def test_changed_word_count_spreads_the_cue():
    cues = [{"start": 1.0, "end": 2.0, "text": "un deux trois quatre"}]
    words = srt_to_caption_words(cues, ORIGINAL)
    assert len(words) == 4
    assert words[0]["start"] == 1.0 and abs(words[-1]["end"] - 2.0) < 1e-9
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(words, words[1:]))


def test_offset_is_taken_back_off(monkeypatch):
    monkeypatch.setenv("CAPTION_OFFSET_SECONDS", "0.5")
    words = srt_to_caption_words([{"start": 1.0, "end": 1.5, "text": "x"}], [])
    assert words[0]["start"] == 0.5


def test_export_then_import_round_trips_the_text():
    transcript = {"segments": [{"words": [
        {"word": " Bonjour", "start": 10.0, "end": 10.3},
        {"word": " le", "start": 10.35, "end": 10.5},
        {"word": " monde", "start": 10.55, "end": 10.95}]}]}
    srt = subtitles.clip_subtitle_text(transcript, 10.0, 12.0, max_chars=14, max_duration=1.2)
    words = srt_to_caption_words(parse_srt(srt), [
        {"word": w["word"], "start": w["start"] - 10, "end": w["end"] - 10}
        for w in transcript["segments"][0]["words"]])
    assert " ".join(w["word"].strip() for w in words) == "Bonjour le monde"


def test_sidecar_written_beside_the_clip(tmp_path):
    transcript = {"segments": [{"words": [{"word": " Salut", "start": 1.0, "end": 1.4}]}]}
    path = subtitles.write_clip_srt(transcript, 0.0, 5.0, str(tmp_path / "Titre_clip_1.mp4"))
    assert path == str(tmp_path / "Titre_clip_1.srt")
    assert "Salut" in open(path, encoding="utf-8-sig").read()
    assert subtitles.write_clip_srt({"segments": []}, 0, 5, str(tmp_path / "x.mp4")) is None


def test_default_look_is_the_campaign_look():
    s = subtitles.AUTO_CAPTION_STYLE
    assert s["style"] == "karaoke" and s["effect"] == "highlight"
    assert s["font_size"] >= 50 and s["alignment"] == "bottom"
    # lower third: the line sits between 15 % and 33 % from the bottom
    assert 0.15 <= subtitles.SAFE_MARGIN_V / 288 <= 0.33


def test_margin_env_is_clamped(monkeypatch):
    monkeypatch.setenv("CAPTION_MARGIN_V_PCT", "5")
    assert subtitles._margin_v_from_env() == round(288 * 0.6)
    monkeypatch.setenv("CAPTION_MARGIN_V_PCT", "nope")
    assert subtitles._margin_v_from_env() == 72


app_module = pytest.importorskip("app")


def _job(tmp_path, monkeypatch, clip):
    job_dir = tmp_path / "job1"
    job_dir.mkdir()
    transcript = {"language": "fr", "segments": [{"words": [
        {"word": " Bonjour", "start": 10.0, "end": 10.3},
        {"word": " le", "start": 10.35, "end": 10.5},
        {"word": " mont", "start": 10.55, "end": 10.95}]}]}
    (job_dir / "base_metadata.json").write_text(json.dumps(
        {"transcript": transcript, "shorts": [clip]}))
    monkeypatch.setattr(app_module, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setitem(app_module.jobs, "job1", {"status": "completed"})

    async def _noop(*a, **k):
        return True
    monkeypatch.setattr(app_module, "_ensure_job_files", _noop)
    monkeypatch.setattr(app_module, "_assert_job_owner", _noop)
    return job_dir


def test_endpoint_burns_corrected_words_with_the_recorded_look(tmp_path, monkeypatch):
    style = {"style": "karaoke", "position": "bottom", "font_size": 30,
             "font_name": "Anton", "effect": "pop"}
    job_dir = _job(tmp_path, monkeypatch, {
        "start": 10.0, "end": 12.0, "caption_style": style,
        "video_url": "/videos/job1/subtitled_99_base_clip_1.mp4"})
    seen = {}

    async def fake_add(req, request):
        seen["req"] = req
        return {"success": True, "new_video_url": "/videos/job1/new.mp4"}
    monkeypatch.setattr(app_module, "add_subtitles", fake_add)

    body = app_module.SrtImportRequest(
        srt="1\n00:00:00,000 --> 00:00:01,000\nBonjour le monde\n")
    res = asyncio.run(app_module.import_clip_srt("job1", 0, body, None))
    req = seen["req"]
    assert [w.text for w in req.words] == ["Bonjour", "le", "monde"]
    assert req.words[2].startMs == 550          # Whisper timing kept
    assert req.font_size == 30 and req.effect == "pop"
    assert res["words"] == 3
    kept = job_dir / "base_clip_1.srt"           # stored beside the clean clip
    assert "monde" in kept.read_text(encoding="utf-8-sig")


def test_endpoint_refuses_garbage(tmp_path, monkeypatch):
    _job(tmp_path, monkeypatch, {"start": 10.0, "end": 12.0})
    with pytest.raises(app_module.HTTPException) as e:
        asyncio.run(app_module.import_clip_srt(
            "job1", 0, app_module.SrtImportRequest(srt="pas un srt"), None))
    assert e.value.status_code == 400
