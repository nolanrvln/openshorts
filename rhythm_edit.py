"""Rhythm edit (fork): jump cuts and zooms that follow the speech, in one ffmpeg pass.

Pro mode (``pro_mode.py``) does the full talking-head re-edit but walks every
frame through Python: minutes of CPU per clip, so it stays opt-in. This is its
light sibling, cheap enough to run on every clip of a job:

- the dead air goes: the same silence measure as pro mode (audio, never inside
  a word) plus the hesitation sounds Whisper wrote down ("euh", "um");
- each cut changes the scale (``LEVELS``), so the jump reads as a camera
  change instead of a glitch, and a stretch longer than ``MAX_BEAT`` is split
  where an editor would (a sentence start, a pause);
- an attack push in the first ``ATTACK_SECONDS`` (the pattern interrupt of the
  hook) and a short punch on strong words (a figure, an exclamation).

Zooms only touch the stretches the render framed on one person (TRACK layout
ranges): zooming a split screen or a screencast would crop what is shown. The
zoom centre sits at ``ANCHOR_Y`` of the height, where TRACK puts the face.

The result is a ``recut_`` file with its ``recipe``, exactly like a pro mode
conversion (``mode: pro``, ``pro_engine: rhythm``), so captions, the hook, the
clip editor and the dashboard's "normal" switch treat it the same way.

``RHYTHM_EDIT=1`` turns it on in the job pipeline. Off by default.
"""
import os
import re
import subprocess
import time

ENABLED_ENV = "RHYTHM_EDIT"

# Scale of consecutive shots, cycling. Small on purpose: TRACK already frames
# the face, past ~15% the head starts to touch the top.
LEVELS = (1.00, 1.09, 1.03, 1.13)
MIN_BEAT = 1.6       # never two scale changes closer than this (s)
MAX_BEAT = 4.5       # nor a shot held longer than this
CUT_CHANGES = 0.25   # a cut removing at least this much always changes scale
ATTACK_ZOOM = 0.08   # extra scale reached by the opening push
ATTACK_SECONDS = 0.45
PUNCH_ZOOM = 0.05    # extra scale on a strong word
PUNCH_RISE = 0.15
MAX_ZOOM = 1.20
ANCHOR_Y = 0.40      # zoom centre, as a fraction of the height

FILLER_SOUNDS = {"euh", "heu", "euhm", "hum", "hmm", "mmh", "bah", "ben",
                 "uh", "um", "uhm", "erm", "er", "eh", "ah"}


def enabled():
    return os.environ.get(ENABLED_ENV, "0").strip() == "1"


def _bare(word):
    return re.sub(r"[^\w'’-]", "", str(word).lower())


def filler_spans(words, pad=0.06):
    """Stretches to cut for the hesitation sounds in ``words`` (clip timeline):
    the word plus ``pad`` of air on each side, never past the middle of the gap
    to a neighbouring word, so no real word loses a syllable."""
    out = []
    for k, w in enumerate(words):
        s, e = float(w["s"]), float(w["e"])
        if _bare(w.get("w", "")) not in FILLER_SOUNDS or e <= s:
            continue
        lo, hi = s - pad, e + pad
        if k > 0:
            prev_e = float(words[k - 1]["e"])
            lo = max(lo, (prev_e + s) / 2) if s > prev_e else max(lo, s)
        if k + 1 < len(words):
            next_s = float(words[k + 1]["s"])
            hi = min(hi, (e + next_s) / 2) if next_s > e else min(hi, e)
        out.append((max(0.0, lo), hi))
    return out


def subtract_spans(frames, spans, fps, min_keep=0.30):
    """``frames`` [(first, end)] with the ``spans`` (seconds) taken out;
    a leftover shorter than ``min_keep`` goes too."""
    out = []
    for fa, fb in frames:
        pieces = [(fa, fb)]
        for a, b in spans:
            ca, cb = int(round(a * fps)), int(round(b * fps))
            nxt = []
            for pa, pb in pieces:
                if cb <= pa or ca >= pb:
                    nxt.append((pa, pb))
                    continue
                if ca > pa:
                    nxt.append((pa, ca))
                if cb < pb:
                    nxt.append((cb, pb))
            pieces = nxt
        out.extend(p for p in pieces if p[1] - p[0] >= int(min_keep * fps))
    return out


def is_strong(word):
    """A word worth a punch: a figure, or the end of an exclamation."""
    text = str(word.get("w", ""))
    return bool(re.search(r"\d", text)) or text.rstrip("\"'»”)").endswith("!")


def track_spans(ranges, duration):
    """Clip-timeline stretches framed on one person. No ranges recorded means
    the render did not say: then the whole clip counts as TRACK (the default
    layout), the way pro mode's suggestion reads it."""
    if not ranges:
        return [(0.0, float(duration))]
    out = []
    for r in ranges:
        try:
            if str(r.get("layout", "track")).lower() == "track":
                out.append((float(r["start"]), float(r["end"])))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _framed(t0, t1, spans):
    """True when [t0, t1] lies (almost) entirely inside a TRACK stretch."""
    inside = sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in spans)
    return inside >= 0.9 * max(1e-6, t1 - t0)


def plan_shots(frames, fps, out_words, src_track, src_of_out):
    """Shots on the OUTPUT timeline: [{"f0", "f1", "z", "framed"}].

    ``frames``: kept (first, end) frames on the clip's own timeline.
    ``out_words``: words already on the output timeline. ``src_track``: TRACK
    stretches on the clip timeline; ``src_of_out`` maps an output time back."""
    starts, total = [], 0
    for fa, fb in frames:
        starts.append(total)
        total += fb - fa
    big = set()
    for k in range(1, len(frames)):
        if (frames[k][0] - frames[k - 1][1]) / fps >= CUT_CHANGES:
            big.add(starts[k])

    weight = {}
    for k, w in enumerate(out_words):
        f = int(round(w["s"] * fps))
        prev = out_words[k - 1] if k else None
        if prev and re.search(r"[.!?…]$", str(prev["w"]).strip()):
            weight[f] = 2
        elif prev and w["s"] - prev["e"] > 0.22:
            weight[f] = max(weight.get(f, 0), 1)
    points = set(starts)
    bounds = starts[1:] + [total]
    for a, b in zip(starts, bounds):
        last = a
        while (b - last) / fps > MAX_BEAT:
            lo = last + int(MIN_BEAT * fps)
            hi = min(last + int(MAX_BEAT * fps), b - int(MIN_BEAT * fps))
            window = [f for f in weight if lo <= f <= hi]
            if not window:
                # No sentence or pause to split on: split in the middle of
                # what is left so no shot outstays MAX_BEAT by much.
                mid = last + min(int(MAX_BEAT * fps), (b - last) // 2)
                if mid - last < int(MIN_BEAT * fps) or b - mid < int(MIN_BEAT * fps):
                    break
                last = mid
            else:
                last = max(window, key=lambda f: (weight[f], -abs((f - last) / fps - 3.0)))
            points.add(last)

    change = [0]
    for p in sorted(points):
        if p == 0:
            continue
        gap = (p - change[-1]) / fps
        if gap >= MIN_BEAT or (p in big and gap >= 0.6):
            change.append(p)

    shots, level = [], 0
    for k, f0 in enumerate(change):
        f1 = change[k + 1] if k + 1 < len(change) else total
        framed = _framed(src_of_out(f0 / fps), src_of_out(max(f0, f1 - 1) / fps), src_track)
        z = LEVELS[level % len(LEVELS)] if framed else 1.0
        if framed:
            level += 1
        shots.append({"f0": f0, "f1": f1, "z": z, "framed": framed})
    return shots, total


def punches(shots, out_words, fps):
    """Output frames where a strong word starts, one per shot at most, inside
    a framed shot and not in the attack."""
    out, used = [], set()
    for w in out_words:
        if not is_strong(w):
            continue
        f = int(round(w["s"] * fps))
        if f < int(ATTACK_SECONDS * fps * 2):
            continue
        for k, s in enumerate(shots):
            if s["f0"] <= f < s["f1"]:
                if s["framed"] and k not in used and s["f1"] - f >= int(0.5 * fps):
                    out.append(f)
                    used.add(k)
                break
    return out


def zoom_expression(shots, punch_frames, fps):
    """zoompan ``z`` expression over the output frame number ``on``."""
    rise = max(1, int(round(PUNCH_RISE * fps)))
    attack = max(1, int(round(ATTACK_SECONDS * fps)))
    terms = []
    for k, s in enumerate(shots):
        z = f"{s['z']:.4f}"
        if k == 0 and s["framed"]:
            # Opening push: ease from the shot's scale to + ATTACK_ZOOM.
            z = (f"({s['z']:.4f}+{ATTACK_ZOOM:.4f}*"
                 f"(1-pow(1-min(on/{attack},1),2)))")
        for f in punch_frames:
            if s["f0"] <= f < s["f1"]:
                z = f"({z}+{PUNCH_ZOOM:.4f}*min(max((on-{f})/{rise},0),1))"
        terms.append((s["f1"], f"min({z},{MAX_ZOOM:.4f})"))
    expr = terms[-1][1] if terms else "1"
    for f1, z in reversed(terms[:-1]):
        expr = f"if(lt(on,{f1}),{z},{expr})"
    return expr


def build_filter(frames, fps, width, height, zexpr, rate):
    """filter_complex: keep the frames, renumber, zoom, same size out."""
    sel = "+".join(f"between(n,{fa},{fb - 1})" for fa, fb in frames)
    asel = "+".join(f"between(t,{fa / fps:.4f},{fb / fps:.4f})" for fa, fb in frames)
    x = "iw/2-(iw/zoom/2)"
    y = f"ih*{ANCHOR_Y}-(ih/zoom*{ANCHOR_Y})"
    return (f"[0:v]select='{sel}',setpts=N/FRAME_RATE/TB,"
            f"zoompan=z='{zexpr}':x='{x}':y='{y}':d=1:s={width}x{height}:fps={rate},"
            f"setsar=1,format=yuv420p[v];"
            f"[0:a]aselect='{asel}',asetpts=N/SR/TB[a]")


def render(clip_path, out_path, words=(), ranges=()):
    """Cut and zoom ``clip_path`` (a clean 9:16 clip) to ``out_path``.

    ``words``: [{"w", "s", "e"}] on the clip's timeline; ``ranges``: its layout
    ranges. Returns {"keep": [[start, end], ...] seconds of the clip that
    survive, "duration", "shots", "zoomed", "punches"}. Raises
    pro_mode.NotApplicable on a horizontal clip."""
    import pro_mode
    from ffmpeg_utils import METADATA_SCRUB, QUALITY, video_encode_args

    width, height, fps, rate, duration = pro_mode.probe(clip_path)
    if height <= width:
        raise pro_mode.NotApplicable("rhythm edit needs a vertical clip")
    words = sorted(({"w": str(w.get("w", "")), "s": float(w["s"]), "e": float(w["e"])}
                    for w in words), key=lambda w: w["s"])
    audio = pro_mode.load_audio(clip_path)
    spoken = [w for w in words if _bare(w["w"]) not in FILLER_SOUNDS]
    frames = pro_mode.keep_frames(pro_mode.silences(pro_mode.envelope_db(audio)),
                                  spoken, duration, fps)
    trimmed = subtract_spans(frames, filler_spans(words), fps)
    if sum(b - a for a, b in trimmed) >= pro_mode.MIN_RESULT_SECONDS * fps:
        frames = trimmed
    to_out = pro_mode.to_output_time(frames, fps)
    out_words = [{"w": w["w"], "s": to_out(w["s"]), "e": to_out(w["e"])} for w in spoken]

    def src_of_out(t):
        f, o = t * fps, 0
        for fa, fb in frames:
            if f < o + (fb - fa):
                return (fa + (f - o)) / fps
            o += fb - fa
        return frames[-1][1] / fps

    shots, total = plan_shots(frames, fps, out_words,
                              track_spans(ranges, duration), src_of_out)
    punch = punches(shots, out_words, fps)
    graph = build_filter(frames, fps, width, height, zoom_expression(shots, punch, fps), rate)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", clip_path,
           "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
           *video_encode_args(QUALITY), "-c:a", "aac", "-b:a", "192k",
           *METADATA_SCRUB, "-movflags", "+faststart", out_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=1800)
    except Exception:
        if os.path.exists(out_path):
            os.remove(out_path)
        raise
    return {"keep": [[round(fa / fps, 3), round(fb / fps, 3)] for fa, fb in frames],
            "duration": round(total / fps, 3), "shots": len(shots),
            "zoomed": sum(1 for s in shots if s["framed"]), "punches": len(punch)}


def convert(base_path, clean_name, clip, transcript):
    """Rhythm edit of a clip from its clean file ``base_path``.

    Same contract as ``pro_mode.convert``: returns (clean recut filename,
    updates for the clip's metadata), the updates carrying the new ``recipe``
    and ``pro_before`` so the "normal" switch undoes it."""
    import uuid

    import layout_ranges
    import pro_mode
    recipe = clip.get("recipe") or {}
    whole = {"start": float(clip.get("start", 0) or 0), "end": float(clip.get("end", 0) or 0)}
    segments = recipe.get("segments") or [dict(whole)]
    ranges = clip.get("layout_ranges") or layout_ranges.read(base_path)
    out_name = f"recut_{int(time.time())}_{uuid.uuid4().hex[:6]}_{clean_name}"
    out_path = os.path.join(os.path.dirname(base_path), out_name)
    words = pro_mode.words_for(transcript, segments)
    result = render(base_path, out_path, words, ranges)

    kept = [{"start": a, "end": b} for a, b in result["keep"]]
    new_segments = pro_mode.source_segments(result["keep"], segments)
    new_ranges = layout_ranges.write(out_path, [
        (r["start"], r["end"], r["layout"], r.get("content"))
        for r in layout_ranges.remap(ranges, kept)])
    new_recipe = {"v": 1, "segments": new_segments,
                  "canonical_range": recipe.get("canonical_range") or dict(whole)}
    if recipe.get("framing"):
        new_recipe["framing"] = recipe["framing"]
    before = {key: clip.get(key) for key in pro_mode._REPLACED}
    before["base"] = os.path.basename(base_path)
    updates = {
        "mode": "pro", "pro_engine": "rhythm", "pro_before": before,
        "recipe": new_recipe, "pro_titles": [],
        "start": min(s["start"] for s in new_segments),
        "end": max(s["end"] for s in new_segments),
        "layout_ranges": new_ranges,
        "crop_overrides": None, "caption_words": None,
        "rhythm": {k: result[k] for k in ("shots", "zoomed", "punches", "duration")},
    }
    return out_name, updates
