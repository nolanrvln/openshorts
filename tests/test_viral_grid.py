"""The viral grid (hook 30, complete idea 20, emotion 20, rhythm 15, loop 15).

The model returns one sub-score per criterion; the clip's ``predicted_score``
is their sum, recomputed in code so it stays an absolute 0-100 that can be
compared across detail calls and across the 20-minute blocks of a long video.
Small local models (Ollama 7-8B) get the scale wrong in two ways, both handled
here: a criterion graded on 100 instead of its weight, and missing sub-scores.
"""
import re

import pytest

from clip_selection import (VIRAL_GRID, apply_viral_grid, grid_breakdown,
                            hook_quote)


def _clip(**scores):
    clip = {"start": 10.0, "end": 40.0, "predicted_score": 55}
    clip.update({f"score_{k}": v for k, v in scores.items()})
    return clip


class TestGridWeights:
    def test_weights_sum_to_100(self):
        assert sum(w for _, w in VIRAL_GRID) == 100

    def test_order_and_weights_match_the_spec(self):
        assert VIRAL_GRID == (("hook", 30), ("complete_idea", 20),
                              ("emotion", 20), ("rhythm", 15), ("loop", 15))


class TestApplyViralGrid:
    def test_sum_replaces_the_model_total(self):
        clip = apply_viral_grid(_clip(hook=27, complete_idea=15, emotion=12,
                                      rhythm=10, loop=6))
        assert clip["predicted_score"] == 70
        assert clip["score_breakdown"] == {"hook": 27, "complete_idea": 15,
                                           "emotion": 12, "rhythm": 10, "loop": 6}
        # The flat sub-score keys are folded into the breakdown.
        assert not any(k.startswith("score_") and k != "score_breakdown" for k in clip)

    def test_slight_overshoot_is_clamped_to_the_weight(self):
        clip = apply_viral_grid(_clip(hook=30, complete_idea=20, emotion=20,
                                      rhythm=18, loop=15))
        assert clip["score_breakdown"]["rhythm"] == 15
        assert clip["predicted_score"] == 100

    def test_every_criterion_on_100_is_rescaled(self):
        # A 7B model grading each criterion out of 100.
        clip = apply_viral_grid(_clip(hook=80, complete_idea=50, emotion=100,
                                      rhythm=40, loop=0))
        assert clip["score_breakdown"] == {"hook": 24, "complete_idea": 10,
                                           "emotion": 20, "rhythm": 6, "loop": 0}
        assert clip["predicted_score"] == 60

    def test_negative_and_garbage_values(self):
        clip = apply_viral_grid(_clip(hook=-5, complete_idea="12", emotion="n/a",
                                      rhythm=None, loop=7.6))
        assert clip["score_breakdown"] == {"hook": 0, "complete_idea": 12,
                                           "emotion": 0, "rhythm": 0, "loop": 8}
        assert clip["predicted_score"] == 20

    def test_no_sub_scores_keeps_the_model_total(self):
        # Vision path, or a model that ignored the grid: nothing to recompute.
        clip = apply_viral_grid({"start": 0, "end": 30, "predicted_score": 64,
                                 "score_hook": None})
        assert clip["predicted_score"] == 64
        assert "score_breakdown" not in clip

    def test_score_stays_an_int_in_range(self):
        for raw in (0, 15, 30, 99, 1000):
            clip = apply_viral_grid(_clip(hook=raw, complete_idea=raw,
                                          emotion=raw, rhythm=raw, loop=raw))
            assert isinstance(clip["predicted_score"], int)
            assert 0 <= clip["predicted_score"] <= 100

    def test_breakdown_is_none_without_sub_scores(self):
        assert grid_breakdown({"predicted_score": 50}) is None


def _words(text, start=0.0, step=0.4):
    return [{"w": w, "s": start + i * step, "e": start + i * step + 0.3}
            for i, w in enumerate(text.split())]


class TestHookQuote:
    def test_quotes_the_first_seconds_of_the_clip(self):
        words = _words("blabla avant. Personne ne te dit ça mais "
                       "tout le monde se trompe sur ce point précis et voilà")
        start = words[2]["s"] - 0.1
        quote = hook_quote(words, start, start + 30)
        assert quote.startswith("Personne ne te dit ça")
        assert "avant" not in quote

    def test_stops_at_the_end_of_the_first_sentence(self):
        words = _words("J'ai perdu 40 000 euros en une nuit. Et le pire c'est que")
        assert hook_quote(words, 0.0, 30.0) == "J'ai perdu 40 000 euros en une nuit."

    def test_caps_the_length(self):
        words = _words(" ".join(["mot"] * 60), step=0.1)
        quote = hook_quote(words, 0.0, 30.0)
        assert len(quote.split()) <= 15
        assert quote.endswith("…")

    def test_handles_whisper_spacing(self):
        words = [{"w": " Bonjour", "s": 0.0, "e": 0.3}, {"w": " à", "s": 0.4, "e": 0.5},
                 {"w": " tous!", "s": 0.6, "e": 0.9}]
        assert hook_quote(words, 0.0, 20.0) == "Bonjour à tous!"

    def test_empty_when_no_words(self):
        assert hook_quote([], 0.0, 20.0) == ""
        assert hook_quote(_words("loin après", start=100), 0.0, 20.0) == ""


class TestPromptsCarryTheGrid:
    gw = None

    @pytest.fixture(autouse=True)
    def _gw(self):
        self.gw = pytest.importorskip("gemini_worker")

    def _detail(self, language="fr"):
        return self.gw.DETAIL_PROMPT_TEMPLATE.format(
            video_duration=600, language=language, min_clips=5, max_clips=10,
            min_secs=20.0, max_secs=60.0, windows_json="[]")

    def test_detail_prompt_names_every_criterion_and_weight(self):
        prompt = self._detail()
        for key, weight in VIRAL_GRID:
            assert f'"score_{key}"' in prompt
            assert f"/{weight}" in prompt

    def test_detail_prompt_has_french_hook_examples(self):
        prompt = self._detail()
        assert "Personne ne te dit" in prompt
        assert "du coup" in prompt  # French fillers to avoid at the start
        assert "20 to 60 seconds" in prompt
        assert re.findall(r"\{[a-z_]+\}", prompt) == []

    def test_score_prompt_uses_the_grid(self):
        prompt = self.gw.SCORE_PROMPT_TEMPLATE.format(
            language="fr", video_duration=600, windows_json="[]")
        for _, weight in VIRAL_GRID:
            assert f"/{weight}" in prompt
        assert re.findall(r"\{[a-z_]+\}", prompt) == []

    def test_detail_schema_accepts_a_model_that_skips_sub_scores(self):
        clip = self.gw.DetailClipModel.model_validate({
            "start": 1, "end": 30, "source_window_id": "w1", "predicted_score": 70,
            "video_description_for_tiktok": "d", "video_description_for_instagram": "d",
            "video_title_for_youtube_short": "t", "viral_hook_text": "h"})
        assert clip.score_hook is None

    def test_detail_schema_carries_sub_scores(self):
        props = self.gw.DetailClipModel.model_json_schema()["properties"]
        for key, _ in VIRAL_GRID:
            assert f"score_{key}" in props


class TestGetViralClipsAppliesTheGrid:
    """End to end through main.get_viral_clips, with canned model answers."""

    def test_sum_ranks_the_clips_and_the_hook_is_quoted(self, monkeypatch):
        main = pytest.importorskip("main")
        import json

        segments = []
        for i in range(40):
            t = i * 15.0
            segments.append({"start": t, "end": t + 15.0, "text": f"phrase {i}.",
                             "words": [{"word": f" Phrase{i}", "start": t, "end": t + 0.4},
                                       {"word": " numéro.", "start": t + 0.5, "end": t + 0.9}]})
        transcript = {"language": "fr", "segments": segments}

        def clip(start, wid, total, **sub):
            c = {"start": start, "end": start + 30.0, "source_window_id": wid,
                 "predicted_score": total, "video_description_for_tiktok": "d",
                 "video_description_for_instagram": "d",
                 "video_title_for_youtube_short": "t", "viral_hook_text": "h"}
            c.update({f"score_{k}": v for k, v in sub.items()})
            return c

        # The model says 95 for the first clip but its grid adds up to 40;
        # the second says 50 and its grid adds up to 85. The grid wins.
        shorts = [clip(0, "window_001", 95, hook=10, complete_idea=10, emotion=10,
                       rhythm=5, loop=5),
                  clip(120, "window_003", 50, hook=28, complete_idea=18, emotion=15,
                       rhythm=12, loop=12)]
        shorts += [clip(240 + 60 * i, f"window_{5 + i:03d}", 60) for i in range(4)]

        def fake_stage(client, model, prompt, schema):
            if schema is main.gemini_worker.ScoreResponse:
                payload = json.loads(prompt.split("WINDOWS_JSON:")[-1].split("Return only:")[0])
                return {"windows": [{"id": w["id"], "start": 0, "end": 90,
                                     "score": 90 - n, "reason": "r"}
                                    for n, w in enumerate(payload)]}, None
            return {"shorts": [dict(s) for s in shorts]}, None

        monkeypatch.setattr(main, "_run_gemini_stage", fake_stage)
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        monkeypatch.setattr(main.genai, "Client", lambda api_key=None: object())
        out = main.get_viral_clips(transcript, 600.0)["shorts"]

        by_start = {round(c["start"]): c for c in out}
        assert by_start[0]["predicted_score"] == 40
        assert by_start[120]["predicted_score"] == 85
        assert by_start[120]["score_breakdown"]["hook"] == 28
        # No sub-scores: the model's own total stays.
        assert by_start[240]["predicted_score"] == 60
        assert "score_breakdown" not in by_start[240]
        assert by_start[120]["hook_quote"] == "Phrase8 numéro."
        assert all(not k.startswith("score_") or k == "score_breakdown"
                   for c in out for k in c)
