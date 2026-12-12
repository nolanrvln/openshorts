"""Fork: measured quality signals blended into the clip score."""
import clip_quality as cq


def words_at(spec):
    """spec: [(text, start)], each word 0.3 s long."""
    return [{"w": w, "s": s, "e": s + 0.3} for w, s in spec]


def steady(text, start=0.0, step=0.35):
    return words_at([(w, start + i * step) for i, w in enumerate(text.split())])


def test_clean_clip_scores_high_with_hook_signals():
    words = steady("Tu sais pourquoi 9 personnes sur 10 échouent ? " * 3 + "Voilà la raison.")
    end = words[-1]["e"]
    m = cq.measure(words, 0.0, end)
    assert m["end_clean"] and not m["start_filler"]
    assert set(m["hook_signals"]) == {"chiffre", "question", "adresse"}
    assert m["silence_pct"] < 20
    assert cq.score(m) == 100
    assert cq.flags(m) == []


def test_slow_start_filler_and_cut_ending_are_flagged():
    words = steady("euh alors le truc c'est que la plupart des gens font", start=2.0)
    m = cq.measure(words, 0.0, words[-1]["e"])
    assert m["dead_start"] == 2.0 and m["start_filler"] and not m["end_clean"]
    f = cq.flags(m)
    assert f[0].startswith("Début lent (2,0 s")
    assert "Commence par un mot de remplissage" in f
    assert "Finit en pleine phrase" in f
    assert cq.score(m) < 50


def test_dead_air_and_long_pauses():
    words = words_at([("Un", 0), ("deux.", 0.4), ("Trois", 3.0), ("quatre.", 6.0)])
    m = cq.measure(words, 0.0, 6.3)
    assert m["long_pauses"] == 2
    assert m["silence_pct"] > 60
    assert any(x.startswith("Beaucoup de blancs") for x in cq.flags(m))


def test_no_words():
    m = cq.measure([], 0, 10)
    assert cq.score(m) == 0 and cq.flags(m) == ["Aucune parole détectée"]


def test_apply_blends_and_keeps_model_grade(monkeypatch):
    monkeypatch.delenv("CLIP_SIGNAL_WEIGHT", raising=False)
    words = steady("euh alors le truc c'est que la plupart des gens font", start=2.0)
    clip = {"start": 0.0, "end": words[-1]["e"], "predicted_score": 90}
    cq.apply(clip, words)
    q = clip["quality"]["score"]
    assert clip["llm_score"] == 90
    assert clip["predicted_score"] == round(0.8 * 90 + 0.2 * q)
    # Applying twice blends from the model's grade, not from the blend.
    cq.apply(clip, words)
    assert clip["predicted_score"] == round(0.8 * 90 + 0.2 * q)


def test_weight_zero_only_measures(monkeypatch):
    monkeypatch.setenv("CLIP_SIGNAL_WEIGHT", "0")
    words = steady("Phrase complète.")
    clip = {"start": 0.0, "end": 1.0, "predicted_score": 70}
    cq.apply(clip, words)
    assert clip["predicted_score"] == 70 and "llm_score" not in clip
    assert "quality" in clip
