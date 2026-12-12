"""Fork: clip bounds land on whole sentences, fillers dropped at the head."""
import pytest

from clip_selection import (clean_clip_bounds, sentence_ends, sentence_starts,
                            skip_leading_fillers)


def make_words(text, start=0.0, step=0.4, word_len=0.3, pauses=None):
    """One word every ``step`` s; ``pauses`` maps a word index to extra silence
    inserted after it."""
    pauses = pauses or {}
    out, t = [], start
    for i, w in enumerate(text.split()):
        out.append({"w": w, "s": round(t, 3), "e": round(t + word_len, 3)})
        t += step + pauses.get(i, 0.0)
    return out


def bounds_words(words, s, e):
    return " ".join(w["w"] for w in words if w["s"] >= s - 1e-6 and w["e"] <= e + 1e-6)


TEXT = ("Bon alors voilà. Personne ne te dit ça mais la plupart des gens ratent ce détail. "
        "Ils pensent que c'est la chance alors que c'est une méthode simple que tout le monde peut appliquer. "
        "Et le résultat est incroyable quand tu le fais tous les jours sans exception. "
        "Voilà pourquoi je te le dis maintenant avant que tu")


def test_sentence_detection_uses_punctuation_and_pauses():
    words = make_words("un deux trois quatre cinq", pauses={1: 1.0})
    assert sentence_ends(words) == [1, 4]
    assert sentence_starts(words) == [0, 2]
    words = make_words("Fin. Début suite")
    assert 0 in sentence_ends(words) and 1 in sentence_starts(words)


def test_start_moves_back_to_the_sentence_opening_and_end_finishes_the_sentence():
    words = make_words(TEXT)
    # Proposal opens on "dit" (mid-sentence) and stops on "tout" (mid-sentence).
    i_dit = next(i for i, w in enumerate(words) if w["w"] == "dit")
    i_tout = next(i for i, w in enumerate(words) if w["w"] == "tout")
    s, e, info = clean_clip_bounds(words[i_dit]["s"], words[i_tout]["e"], words, 999,
                                   min_duration=5, max_duration=60)
    text = bounds_words(words, s, e)
    assert text.startswith("Personne ne te dit")
    assert text.endswith("appliquer.")
    assert info["start_clean"] and info["end_clean"]


def test_leading_fillers_are_dropped():
    words = make_words(TEXT)
    s, e, info = clean_clip_bounds(0.0, words[16]["e"], words, 999,
                                   min_duration=3, max_duration=60)
    text = bounds_words(words, s, e)
    assert text.startswith("Personne"), text
    assert info["fillers_dropped"] == 3


def test_two_word_fillers():
    words = make_words("du coup en fait la vraie raison est simple.")
    assert skip_leading_fillers(words, 0, len(words) - 1) == 4


def test_duration_bounds_are_kept():
    words = make_words(TEXT)
    i_dit = next(i for i, w in enumerate(words) if w["w"] == "dit")
    i_tout = next(i for i, w in enumerate(words) if w["w"] == "tout")
    s0, e0 = words[i_dit]["s"], words[i_tout]["e"]
    s, e, _ = clean_clip_bounds(s0, e0, words, 999, min_duration=5,
                                max_duration=(e0 - s0) + 0.5)
    assert e - s <= (e0 - s0) + 0.5 + 0.8  # lead/tail silence only


def test_fillers_never_push_below_min_duration():
    words = make_words("Euh donc voilà la réponse.")
    s, e, info = clean_clip_bounds(0.0, words[-1]["e"], words, 999,
                                   min_duration=1.7, max_duration=60)
    assert e - s >= 1.7 - 0.01
    assert info["fillers_dropped"] < 3


def test_nothing_to_clean_keeps_the_proposal_shape():
    words = make_words("Phrase complète ici. Une autre phrase complète.")
    s, e, info = clean_clip_bounds(0.0, words[-1]["e"], words, 999,
                                   min_duration=1, max_duration=60)
    assert bounds_words(words, s, e) == "Phrase complète ici. Une autre phrase complète."
    assert info == {"start_clean": True, "end_clean": True, "fillers_dropped": 0}


def test_empty_words_returns_input():
    assert clean_clip_bounds(1.0, 20.0, [], 30)[:2] == (1.0, 20.0)


def test_unfixable_bounds_fall_back_to_input():
    words = make_words(TEXT)
    s, e, info = clean_clip_bounds(2.0, 6.0, words, 999, min_duration=50, max_duration=51)
    assert (s, e) == (2.0, 6.0)
    assert not info["start_clean"]


def test_llm_backend_strips_thinking_blocks():
    import llm_backend
    raw = '<think>maybe {"a": 1}? no</think>\n{"b": 2}'
    assert llm_backend._strip_thinking(raw) == '{"b": 2}'
    assert llm_backend._strip_thinking('{"c": 3}') == '{"c": 3}'
