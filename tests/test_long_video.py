"""Fork: long sources cut into 20-min blocks with a 1-min overlap."""
import pytest

import long_video as lv


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("LONG_VIDEO_BLOCKS", "LONG_VIDEO_BLOCK_SECONDS", "LONG_VIDEO_OVERLAP_SECONDS",
              "CLIP_TARGET_MAX", "CLIP_MAX_PER_JOB"):
        monkeypatch.delenv(k, raising=False)


def test_short_source_is_one_block():
    assert lv.plan_blocks(600) == [(0.0, 600.0)]
    assert lv.plan_blocks(1260) == [(0.0, 1260.0)]
    assert not lv.is_long(1260)


def test_two_hours_is_six_overlapping_blocks():
    blocks = lv.plan_blocks(7200)
    assert blocks == [(0.0, 1260.0), (1200.0, 2460.0), (2400.0, 3660.0),
                      (3600.0, 4860.0), (4800.0, 6060.0), (6000.0, 7200.0)]
    for (a, b), (c, d) in zip(blocks, blocks[1:]):
        assert b - c == 60.0  # every boundary overlaps by a minute


def test_sliver_tail_is_folded():
    # 2420 s: a second block would start at 1200 and run to the end; no third.
    assert lv.plan_blocks(2420) == [(0.0, 1260.0), (1200.0, 2420.0)]
    # 2430 s: the tail after 2460 would be < 60 s, folded into block 2.
    assert lv.plan_blocks(2490)[-1] == (1200.0, 2490.0)


def test_switch_off(monkeypatch):
    monkeypatch.setenv("LONG_VIDEO_BLOCKS", "0")
    assert not lv.is_long(7200)


def _seg(start, words):
    ws = [{"word": f" {w}", "start": start + i, "end": start + i + 0.8}
          for i, w in enumerate(words)]
    return {"start": ws[0]["start"], "end": ws[-1]["end"],
            "text": " ".join(words), "words": ws}


def test_stitch_keeps_each_word_once():
    # Block A [0, 1260] and B [1200, 2460]: cut at 1230.
    # Words 1228..1233 are heard by both blocks.
    a = {"language": "fr", "segments": [_seg(10, ["début"]),
                                         _seg(1228, ["un", "deux", "trois", "quatre", "cinq", "six"])]}
    b = {"language": "fr", "segments": [_seg(28, ["un", "deux", "trois", "quatre", "cinq", "six"]),
                                         _seg(100, ["fin"])]}
    out = lv.stitch_transcripts([((0.0, 1260.0), a), ((1200.0, 2460.0), b)])
    words = [w["word"].strip() for s in out["segments"] for w in s["words"]]
    assert words == ["début", "un", "deux", "trois", "quatre", "cinq", "six", "fin"]
    starts = [w["start"] for s in out["segments"] for w in s["words"]]
    assert starts == sorted(starts)
    assert out["segments"][-1]["start"] == 1300.0  # back on the source clock
    assert out["language"] == "fr"


def test_slice_moves_to_block_clock():
    tr = {"language": "fr", "segments": [_seg(10, ["a"]), _seg(1250, ["b"]), _seg(2500, ["c"])]}
    part = lv.slice_transcript(tr, 1200.0, 2460.0)
    assert [s["text"] for s in part["segments"]] == ["b"]
    assert part["segments"][0]["start"] == 50.0
    assert part["segments"][0]["words"][0]["start"] == 50.0


def _clip(start, end, score, wid="window_001"):
    return {"start": start, "end": end, "predicted_score": score,
            "source_window_id": wid, "proposed": [start, end], "hook_quote": "x"}


def test_merge_dedupes_the_overlap_and_keeps_best(monkeypatch):
    # The same moment (1220-1250) comes back from block 1 and block 2.
    per_block = [
        (0.0, 0, [_clip(100, 130, 70), _clip(1220, 1250, 60)]),
        (1200.0, 1, [_clip(21, 50, 85), _clip(500, 540, 40)]),
    ]
    out = lv.merge_block_clips(per_block, cap=10)
    assert [(c["start"], c["predicted_score"]) for c in out] == [
        (100.0, 70), (1221.0, 85), (1700.0, 40)]
    assert out[1]["source_window_id"] == "b02_window_001"
    assert out[1]["proposed"] == [1221.0, 1250.0]
    assert out[1]["hook_quote"] == "x"  # extra fields survive the merge


def test_merge_cap_by_score(monkeypatch):
    monkeypatch.setenv("CLIP_TARGET_MAX", "2")
    per_block = [(0.0, 0, [_clip(0, 30, 10), _clip(100, 130, 90)]),
                 (1200.0, 1, [_clip(0, 30, 50)])]
    out = lv.merge_block_clips(per_block)
    assert [c["predicted_score"] for c in out] == [90, 50]


def test_select_clips_runs_per_block():
    tr = {"language": "fr", "segments": [_seg(t, ["mot"]) for t in range(0, 3600, 30)]}
    calls = []

    def fake_select(part, dur, viewer_clips=None):
        calls.append((len(part["segments"]), dur))
        first = part["segments"][0]["start"]
        return {"shorts": [_clip(first, first + 30, 50)],
                "cost_analysis": {"input_tokens": 10, "output_tokens": 1,
                                  "total_cost": 0.0, "model": "m"}}

    res = lv.select_clips(tr, 3600, fake_select)
    assert len(calls) == 3  # 0-1260, 1200-2460, 2400-3600
    assert all(dur <= 1260 for _, dur in calls)
    assert res["cost_analysis"]["input_tokens"] == 30
    assert [c["start"] for c in res["shorts"]] == [0.0, 1200.0, 2400.0]


def test_select_clips_short_source_untouched():
    seen = {}

    def fake_select(part, dur, viewer_clips=None):
        seen["args"] = (part, dur, viewer_clips)
        return {"shorts": []}

    tr = {"segments": []}
    lv.select_clips(tr, 600, fake_select, viewer_clips=["v"])
    assert seen["args"] == (tr, 600, ["v"])
