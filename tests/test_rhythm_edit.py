"""Fork: rhythm edit (jump cuts + zooms in one ffmpeg pass)."""
import os
import shutil
import subprocess

import pytest

import rhythm_edit as re_


def test_filler_spans_stop_at_the_middle_of_the_gaps():
    words = [{"w": "a", "s": 0.0, "e": 0.3}, {"w": "euh,", "s": 0.4, "e": 0.7},
             {"w": "b", "s": 0.8, "e": 1.1}]
    assert re_.filler_spans(words) == [(0.35, 0.75)]
    assert re_.filler_spans([{"w": "donc", "s": 0, "e": 1}]) == []


def test_subtract_spans_removes_and_drops_scraps():
    frames = [(0, 300)]  # 10 s at 30 fps
    out = re_.subtract_spans(frames, [(2.0, 2.5), (9.9, 10.0)], 30)
    assert out == [(0, 60), (75, 297)]
    # A leftover under min_keep goes.
    assert re_.subtract_spans([(0, 30)], [(0.1, 0.9)], 30) == []


def test_track_spans_default_to_whole_clip():
    assert re_.track_spans([], 12) == [(0.0, 12.0)]
    ranges = [{"start": 0, "end": 5, "layout": "track"},
              {"start": 5, "end": 9, "layout": "split"}]
    assert re_.track_spans(ranges, 9) == [(0.0, 5.0)]


def _plan(frames, words, track, fps=30):
    to_src = lambda t: t  # noqa: E731 - frames below are contiguous enough
    return re_.plan_shots(frames, fps, words, track, to_src)


def test_each_real_cut_changes_scale_and_long_shots_are_split():
    fps = 30
    frames = [(0, 150), (180, 600)]  # a cut at 5 s, then a 14 s stretch
    words = [{"w": "phrase.", "s": t, "e": t + 0.3} for t in (6.0, 9.0, 12.0)]
    words += [{"w": "Nouvelle", "s": t + 0.5, "e": t + 0.8} for t in (6.0, 9.0, 12.0)]
    words.sort(key=lambda w: w["s"])
    shots, total = _plan(frames, words, [(0, 100)], fps)
    assert total == 570
    assert shots[0]["f0"] == 0 and 150 in [s["f0"] for s in shots]
    assert all((s["f1"] - s["f0"]) / fps <= re_.MAX_BEAT + 0.01 for s in shots)
    zs = [s["z"] for s in shots]
    assert all(a != b for a, b in zip(zs, zs[1:]))


def test_no_zoom_outside_track():
    shots, _ = _plan([(0, 90), (120, 240)], [], [], 30)
    assert all(s["z"] == 1.0 and not s["framed"] for s in shots)
    expr = re_.zoom_expression(shots, [], 30)
    assert "pow" not in expr  # no attack push on an unframed opening


def test_zoom_expression_shape():
    shots = [{"f0": 0, "f1": 60, "z": 1.0, "framed": True},
             {"f0": 60, "f1": 150, "z": 1.09, "framed": True}]
    expr = re_.zoom_expression(shots, [90], 30)
    assert expr.startswith("if(lt(on,60),")
    assert "pow(" in expr and "(on-90)" in expr
    assert expr.count("min(") >= 2


def test_punches_only_on_strong_words_in_framed_shots():
    shots = [{"f0": 0, "f1": 90, "z": 1.0, "framed": True},
             {"f0": 90, "f1": 240, "z": 1.09, "framed": True},
             {"f0": 240, "f1": 400, "z": 1.0, "framed": False}]
    words = [{"w": "40", "s": 4.0, "e": 4.3}, {"w": "incroyable!", "s": 5.0, "e": 5.4},
             {"w": "100", "s": 9.0, "e": 9.3}, {"w": "mot", "s": 2.0, "e": 2.2}]
    assert re_.punches(shots, words, 30) == [120]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_render_cuts_silence_and_keeps_size(tmp_path):
    src = str(tmp_path / "clip.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=270x480:r=30:d=12",
         "-f", "lavfi", "-i", "sine=f=300:d=12", "-filter_complex",
         "[1:a]volume='if(between(t,4,5.5),0,1)':eval=frame[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast",
         "-c:a", "aac", "-shortest", src], check=True)
    words = [{"w": "mot", "s": t / 2, "e": t / 2 + 0.3} for t in range(0, 23)
             if not 4 <= t / 2 <= 5.5]
    out = str(tmp_path / "out.mp4")
    os.environ.setdefault("FFMPEG_ENCODER", "x264")
    result = re_.render(src, out, words, [])
    assert 9.5 < result["duration"] < 11.5
    assert result["keep"][0][0] == 0.0 and len(result["keep"]) >= 2
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height", "-of", "csv=p=0", out],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert probe == "270,480"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_convert_writes_a_recut_with_its_recipe(tmp_path):
    src = str(tmp_path / "job_clip_1.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=270x480:r=30:d=10",
         "-f", "lavfi", "-i", "sine=f=300:d=10", "-filter_complex",
         "[1:a]volume='if(between(t,3,4.5),0,1)':eval=frame[a]",
         "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast",
         "-c:a", "aac", "-shortest", src], check=True)
    # The clip was cut from 100-110 s of the source.
    words = [{"word": " mot", "start": 100 + t / 2, "end": 100 + t / 2 + 0.3}
             for t in range(0, 19) if not 3 <= t / 2 <= 4.5]
    transcript = {"segments": [{"start": 100, "end": 110, "text": "", "words": words}]}
    clip = {"start": 100.0, "end": 110.0}
    os.environ.setdefault("FFMPEG_ENCODER", "x264")
    name, updates = re_.convert(src, "job_clip_1.mp4", clip, transcript)
    assert name.startswith("recut_") and os.path.exists(tmp_path / name)
    assert updates["mode"] == "pro" and updates["pro_engine"] == "rhythm"
    assert updates["pro_before"]["base"] == "job_clip_1.mp4"
    segs = updates["recipe"]["segments"]
    assert len(segs) >= 2 and segs[0]["start"] == 100.0
    assert all(100.0 <= s["start"] < s["end"] <= 110.0 for s in segs)
