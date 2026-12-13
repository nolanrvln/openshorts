"""Measured quality signals for a picked clip (fork).

The moment picker is a language model reading a transcript: it is good at
"is this interesting" and bad at "does this clip start half a second into
silence" or "how much of it is dead air". Those are measurable from the word
timestamps, so they are measured here, after the bounds are final:

- dead air before the first word, share of silence, long pauses inside;
- speech rate (words per second);
- a filler as the first word, a last word that does not end a sentence;
- hook signals in the first 3 seconds: a figure, a question, the viewer
  addressed directly ("tu", "vous", "you").

``apply`` stores them on the clip (``quality``: the measures, a 0-100
``score`` and plain-French ``flags`` for the dashboard) and a ``rank_score``:
``predicted_score`` blended with that score, weight ``CLIP_SIGNAL_WEIGHT``
(0.2 by default, 0 = the model's grade alone). ``predicted_score`` is never
changed. ``clip_selection.trim_to_best`` ranks by ``rank_score`` when there is
one, and the blend runs before the blocks of a long source are merged, so it
decides which clips survive ``long_video.trim_to_best``.
"""
import os
import re

HOOK_SECONDS = 3.0
JOIN_GAP = 0.25        # words closer than this count as continuous speech
LONG_PAUSE = 1.0
SLOW_WPS = 1.8         # French talk runs ~2.5-3.5 words per second
DEAD_START = 0.6

FILLERS = {"euh", "heu", "hum", "hmm", "bah", "ben", "bon", "alors", "donc",
           "voilà", "voila", "enfin", "bref", "ouais", "ok", "okay",
           "um", "uh", "uhm", "erm", "so", "like", "well", "anyway", "yeah"}
ADDRESS = {"tu", "t'", "te", "toi", "ton", "ta", "tes", "vous", "votre", "vos",
           "you", "your", "you're"}


def weight():
    try:
        return min(1.0, max(0.0, float(os.environ.get("CLIP_SIGNAL_WEIGHT", "0.2"))))
    except ValueError:
        return 0.2


def _bare(text):
    return re.sub(r"[^\w'’-]", "", str(text).lower()).replace("’", "'")


def _ends_sentence(text):
    return str(text).strip().rstrip("\"'»”)").endswith((".", "!", "?", "…"))


def clip_words(words, start, end):
    return [w for w in words
            if float(w["s"]) >= start - 0.05 and float(w["e"]) <= end + 0.05]


def measure(words, start, end):
    """Signals of the clip [start, end] given the transcript's ``words``
    ([{'w', 's', 'e'}], any timeline as long as start/end share it)."""
    start, end = float(start), float(end)
    duration = max(1e-6, end - start)
    ws = clip_words(words, start, end)
    if not ws:
        return {"duration": round(duration, 2), "words": 0, "wps": 0.0,
                "silence_pct": 100, "dead_start": round(duration, 2),
                "long_pauses": 0, "start_filler": False, "end_clean": False,
                "hook_signals": []}

    speech, cur = 0.0, None
    long_pauses = 0
    for w in ws:
        s, e = float(w["s"]), float(w["e"])
        if cur and s - cur[1] <= JOIN_GAP:
            cur = (cur[0], max(cur[1], e))
            continue
        if cur:
            speech += cur[1] - cur[0]
            if s - cur[1] >= LONG_PAUSE:
                long_pauses += 1
        cur = (s, e)
    speech += cur[1] - cur[0]

    hook = [w for w in ws if float(w["s"]) < start + HOOK_SECONDS]
    signals = []
    if any(re.search(r"\d", str(w["w"])) for w in hook):
        signals.append("chiffre")
    if any("?" in str(w["w"]) for w in hook):
        signals.append("question")
    if any(_bare(w["w"]) in ADDRESS or _bare(w["w"]).startswith("t'") for w in hook):
        signals.append("adresse")

    return {
        "duration": round(duration, 2),
        "words": len(ws),
        "wps": round(len(ws) / duration, 2),
        "silence_pct": int(round(100 * max(0.0, 1 - speech / duration))),
        "dead_start": round(max(0.0, float(ws[0]["s"]) - start), 2),
        "long_pauses": long_pauses,
        "start_filler": _bare(ws[0]["w"]) in FILLERS,
        "end_clean": _ends_sentence(ws[-1]["w"]),
        "hook_signals": signals,
    }


def score(m):
    """0-100 from the measures: 85 for a clean clip, +5 per hook signal,
    minus what a viewer would feel (slow start, filler, cut-off ending, dead
    air, slow delivery)."""
    if not m.get("words"):
        return 0
    s = 85.0 + 5 * len(m.get("hook_signals") or [])
    if m["dead_start"] > DEAD_START:
        s -= min(25.0, (m["dead_start"] - DEAD_START) * 25)
    if m["start_filler"]:
        s -= 15
    if not m["end_clean"]:
        s -= 15
    if m["silence_pct"] > 25:
        s -= min(25.0, (m["silence_pct"] - 25) * 1.0)
    if m["wps"] < SLOW_WPS:
        s -= min(20.0, (SLOW_WPS - m["wps"]) * 25)
    s -= min(15, 5 * m["long_pauses"])
    return int(round(min(100.0, max(0.0, s))))


def flags(m):
    """What to look at before posting, in French, worst first."""
    out = []
    if not m.get("words"):
        return ["Aucune parole détectée"]
    if m["dead_start"] > DEAD_START:
        out.append(f"Début lent ({m['dead_start']:.1f} s sans parole)".replace(".", ","))
    if m["start_filler"]:
        out.append("Commence par un mot de remplissage")
    if not m["end_clean"]:
        out.append("Finit en pleine phrase")
    if m["silence_pct"] > 25:
        out.append(f"Beaucoup de blancs ({m['silence_pct']} %)")
    if m["wps"] < SLOW_WPS:
        out.append("Débit lent")
    if m["long_pauses"]:
        out.append(f"{m['long_pauses']} pause(s) de plus d'1 s")
    if not m["hook_signals"]:
        out.append("Accroche sans chiffre, question ni « tu »")
    return out


def apply(clip, words, blend=None):
    """Measure ``clip`` (its final start/end) and store ``rank_score``, its
    ``predicted_score`` blended with the measured score. ``predicted_score``
    itself is left alone: it is the model's grade (the viral grid's sum)."""
    m = measure(words, clip.get("start", 0), clip.get("end", 0))
    q = score(m)
    clip["quality"] = {**m, "score": q, "flags": flags(m)}
    w = weight() if blend is None else blend
    raw = clip.get("predicted_score")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        clip["rank_score"] = int(round((1 - w) * float(raw) + w * q))
    return clip
