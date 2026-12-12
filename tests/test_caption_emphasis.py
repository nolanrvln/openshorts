"""Fork: strong words stay coloured in the captions (CAPTION_EMPHASIS)."""
import subtitles


def transcript():
    words = "Personne ne gagne 40 euros comme ça".split()
    return {"segments": [{"start": 0, "end": 3.5, "text": " ".join(words), "words": [
        {"word": " " + w, "start": i * 0.5, "end": i * 0.5 + 0.4} for i, w in enumerate(words)]}]}


def render(tmp_path, **kw):
    out = tmp_path / "c.ass"
    assert subtitles.generate_ass(transcript(), 0, 3.5, str(out), max_chars=60, max_duration=10,
                                  highlight_color="#FFE500", **kw)
    return [l for l in out.read_text(encoding="utf-8-sig").splitlines()
            if l.startswith("Dialogue:")]


def test_is_emphasis_word():
    assert subtitles.is_emphasis_word("40")
    assert subtitles.is_emphasis_word("Jamais,")
    assert subtitles.is_emphasis_word("dingue!")
    assert not subtitles.is_emphasis_word("comme")
    assert not subtitles.is_emphasis_word("")


def test_emphasis_colours_strong_words_when_not_spoken(tmp_path):
    events = render(tmp_path, emphasis=True)
    # While "ça" (last word) is spoken, "Personne", "40" and "euros" keep the
    # highlight colour; "gagne" does not.
    last = events[-1]
    colour = "{\\c&H00E5FF&}"
    assert f"{colour}Personne" in last and f"{colour}40" in last and f"{colour}euros" in last
    assert f"{colour}gagne" not in last


def test_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("CAPTION_EMPHASIS", raising=False)
    last = render(tmp_path)[-1]
    assert "Personne {" not in last and "{\\c&H00E5FF&}Personne" not in last
    monkeypatch.setenv("CAPTION_EMPHASIS", "1")
    assert "{\\c&H00E5FF&}Personne" in render(tmp_path)[-1]
