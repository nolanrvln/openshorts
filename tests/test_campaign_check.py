"""Fork, chantier 3: the campaign check before export."""
import json
import shutil
import subprocess

import pytest

import campaign_check as cc

GOOD = {"width": 1080, "height": 1920, "duration": 35.0, "tags": {"encoder": "Lavf61"}}


def _status(result, cid):
    return next(c["status"] for c in result["checks"] if c["id"] == cid)


def test_a_clean_vertical_clip_passes():
    r = cc.evaluate(GOOD, "clip.mp4", {"hashtags": ["#exemple"]}, "Super clip #exemple")
    assert r["ok"] and _status(r, "tags") == "ok"


@pytest.mark.parametrize("w,h", [(1920, 1080), (1080, 1350), (1000, 1920)])
def test_wrong_ratio_fails(w, h):
    r = cc.evaluate({**GOOD, "width": w, "height": h})
    assert not r["ok"] and _status(r, "format") == "fail"


def test_small_vertical_is_only_a_warning():
    r = cc.evaluate({**GOOD, "width": 540, "height": 960})
    assert r["ok"] and _status(r, "format") == "warn"


@pytest.mark.parametrize("d,ok", [(19.9, False), (20.0, True), (60.0, True), (61.0, False)])
def test_duration_bounds(d, ok):
    assert cc.evaluate({**GOOD, "duration": d})["ok"] is ok


def test_campaign_can_change_the_bounds():
    assert cc.evaluate({**GOOD, "duration": 90}, campaign={"duree_max": 120})["ok"]


def test_watermark_signals_fail(tmp_path):
    assert not cc.evaluate(GOOD, "wm_clip.mp4")["ok"]
    (tmp_path / ".marked").write_text("")
    assert not cc.evaluate(GOOD, "clip.mp4", job_dir=str(tmp_path))["ok"]
    assert not cc.evaluate({**GOOD, "tags": {"comment": "Made with OpenShorts"}})["ok"]
    assert not cc.evaluate(GOOD, text="Clip généré par OpenShorts")["ok"]


def test_missing_tags_warn_and_are_listed():
    camp = {"nom": "X", "hashtags": ["#exemple", "#ad"], "mentions": ["@createur"],
            "consignes": ["Lien en bio"]}
    r = cc.evaluate(GOOD, campaign=camp, text="#exemplebis @createur")
    assert r["ok"] and _status(r, "tags") == "warn"
    detail = next(c["detail"] for c in r["checks"] if c["id"] == "tags")
    assert "#exemple" in detail and "#ad" in detail and "@createur" not in detail
    report = cc.format_report(r)
    assert "[ ] Lien en bio" in report and "[ ] #ad" in report


def test_load_campaign(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CAMPAIGN_FILE", raising=False)
    assert cc.load_campaign() == {}
    (tmp_path / "campaign.json").write_text(json.dumps({"nom": "Y"}), encoding="utf-8")
    assert cc.load_campaign()["nom"] == "Y"
    (tmp_path / "campaign.json").write_text("[1]")
    with pytest.raises(ValueError):
        cc.load_campaign()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_probe_on_a_real_file(tmp_path):
    out = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "color=black:s=360x640:d=21", "-c:v", "libx264", str(out)], check=True)
    r = cc.check_clip(str(out), {}, "")
    assert _status(r, "format") == "warn" and _status(r, "duree") == "ok"
