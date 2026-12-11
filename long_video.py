"""Long sources (up to ~2 h): transcribe and pick clips block by block.

A source longer than one block plus its overlap is cut into blocks of
``LONG_VIDEO_BLOCK_SECONDS`` (1200 s, 20 min) that overlap by
``LONG_VIDEO_OVERLAP_SECONDS`` (60 s), so a clip of up to a minute always
fits whole inside at least one block.

* Transcription: each block's audio is extracted (16 kHz mono WAV) and
  transcribed on its own, then the block transcripts are stitched back on
  the source's clock. In an overlap, words before its midpoint come from the
  earlier block and the rest from the later one: no word twice, none lost.
  Every finished block is checkpointed in the job directory, so a run that
  dies at minute 90 restarts at the block it was on, not at zero.
* Selection: the stitched transcript is sliced per block (with the overlap),
  ``main.get_viral_clips`` runs on each slice on the block's own clock, the
  clips are shifted back to source time, merged, de-duplicated
  (``clip_selection.dedupe_overlapping``: the overlap makes the same moment
  come back from two blocks) and cut to the best ``CLIP_TARGET_MAX`` (else
  ``CLIP_MAX_PER_JOB``) by ``predicted_score`` (``trim_to_best``).

``LONG_VIDEO_BLOCKS=0`` turns both off: the job runs as upstream does.
Pure functions (``plan_blocks``, ``stitch_transcripts``, ``slice_transcript``,
``merge_block_clips``) carry the logic and are unit-tested without ffmpeg or
a model.
"""
import json
import os
import subprocess
import tempfile

import clip_selection

CHECKPOINT_PREFIX = ".long_block_"


def _env_float(name, default):
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def enabled():
    return os.environ.get("LONG_VIDEO_BLOCKS", "1").strip() != "0"


def block_seconds():
    return max(60.0, _env_float("LONG_VIDEO_BLOCK_SECONDS", 1200))


def overlap_seconds():
    return min(max(0.0, _env_float("LONG_VIDEO_OVERLAP_SECONDS", 60)), block_seconds() / 2)


def plan_blocks(duration, block=None, overlap=None):
    """``[(start, end), ...]`` covering ``[0, duration]``.

    Block i starts at ``i * block`` and ends ``overlap`` later than the next
    one starts. A tail shorter than the overlap is folded into the previous
    block instead of becoming a block of its own. A source that fits one
    block plus its overlap is a single block.
    """
    block = block_seconds() if block is None else float(block)
    overlap = overlap_seconds() if overlap is None else float(overlap)
    duration = max(0.0, float(duration or 0))
    if duration <= block + overlap:
        return [(0.0, round(duration, 3))]
    blocks = []
    start = 0.0
    while start < duration:
        end = min(duration, start + block + overlap)
        if duration - end < overlap:  # fold a sliver tail into this block
            end = duration
        blocks.append((round(start, 3), round(end, 3)))
        if end >= duration:
            break
        start += block
    return blocks


def is_long(duration):
    return enabled() and len(plan_blocks(duration)) > 1


# --- transcript stitching ----------------------------------------------------

def _cuts(blocks):
    """Where each block hands over to the next: the middle of their overlap."""
    return [(blocks[i][1] + blocks[i + 1][0]) / 2.0 for i in range(len(blocks) - 1)]


def _shift_segment(seg, offset):
    out = dict(seg)
    out["start"] = float(seg.get("start", 0)) + offset
    out["end"] = float(seg.get("end", 0)) + offset
    out["words"] = [dict(w, start=float(w["start"]) + offset, end=float(w["end"]) + offset)
                    for w in seg.get("words") or []]
    return out


def _keep_between(seg, lo, hi):
    """The part of ``seg`` (source clock) whose words start in ``[lo, hi)``,
    or None. A segment without word timestamps goes by its midpoint."""
    words = seg.get("words") or []
    if not words:
        mid = (seg["start"] + seg["end"]) / 2.0
        return seg if lo <= mid < hi else None
    kept = [w for w in words if lo <= w["start"] < hi]
    if not kept:
        return None
    if len(kept) == len(words):
        return seg
    out = dict(seg)
    out["words"] = kept
    out["start"] = kept[0]["start"]
    out["end"] = kept[-1]["end"]
    out["text"] = "".join(w.get("word", "") for w in kept).strip()
    return out


def stitch_transcripts(parts):
    """``parts``: ``[((start, end), transcript_on_block_clock), ...]`` in order.
    Returns one transcript on the source clock, same shape as
    ``transcribe_backends.transcribe_media``."""
    blocks = [b for b, _ in parts]
    cuts = _cuts(blocks)
    segments = []
    langs = {}
    for i, ((b_start, _), tr) in enumerate(parts):
        lo = cuts[i - 1] if i > 0 else float("-inf")
        hi = cuts[i] if i < len(cuts) else float("inf")
        n_words = 0
        for seg in (tr or {}).get("segments") or []:
            kept = _keep_between(_shift_segment(seg, b_start), lo, hi)
            if kept is not None:
                segments.append(kept)
                n_words += len(kept.get("words") or []) or 1
        lang = (tr or {}).get("language")
        if lang:
            langs[lang] = langs.get(lang, 0) + n_words
    segments.sort(key=lambda s: s["start"])
    language = max(langs, key=langs.get) if langs else "unknown"
    text = " ".join(str(s.get("text") or "").strip() for s in segments).strip()
    return {"text": text, "language": language, "segments": segments}


def slice_transcript(transcript, start, end):
    """Segments starting in ``[start, end)``, moved to a clock where ``start``
    is 0 (the block's own clock)."""
    segments = [_shift_segment(s, -start) for s in transcript.get("segments") or []
                if start <= float(s.get("start", 0)) < end]
    text = " ".join(str(s.get("text") or "").strip() for s in segments).strip()
    return {"text": text, "language": transcript.get("language"), "segments": segments}


# --- transcription -----------------------------------------------------------

def _source_key(input_video, duration):
    return {"name": os.path.basename(input_video), "duration": round(float(duration), 1),
            "block": block_seconds(), "overlap": overlap_seconds()}


def _checkpoint_path(output_dir, index):
    return os.path.join(output_dir, f"{CHECKPOINT_PREFIX}{index:02d}.json")


def _load_block(output_dir, index, key):
    path = _checkpoint_path(output_dir, index)
    try:
        with open(path) as f:
            payload = json.load(f)
        if payload.get("source") != key:
            return None
        return payload["transcript"]
    except Exception:
        return None


def _save_block(output_dir, index, key, transcript):
    try:
        with open(_checkpoint_path(output_dir, index), "w") as f:
            json.dump({"source": key, "transcript": transcript}, f)
    except Exception as e:  # best effort, never fails the job
        print(f"⚠️ [long] could not checkpoint block {index + 1}: {e}")


def clear_checkpoints(output_dir):
    try:
        for name in os.listdir(output_dir):
            if name.startswith(CHECKPOINT_PREFIX):
                os.remove(os.path.join(output_dir, name))
    except OSError:
        pass


def _extract_audio(input_video, start, end, out_path):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-loglevel", "error",
         "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", input_video,
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_path],
        check=True, timeout=1800)


def transcribe(input_video, duration, output_dir, transcribe_whole):
    """The source's transcript. Short sources go to ``transcribe_whole``
    (``main.transcribe_video``) unchanged; long ones block by block."""
    if not is_long(duration):
        return transcribe_whole(input_video)

    from transcribe_backends import (NoAudioError, _has_audio_stream, host_asr_slot,
                                     release_models, transcribe_media)
    if not _has_audio_stream(input_video):
        raise NoAudioError(
            "This video has no audio track. OpenShorts finds viral moments from "
            "speech, so it needs a video with audio.")

    blocks = plan_blocks(duration)
    key = _source_key(input_video, duration)
    print(f"🎙️  Long source ({duration / 60:.0f} min): transcribing {len(blocks)} blocks "
          f"of {block_seconds() / 60:.0f} min, {overlap_seconds():.0f} s overlap.")
    parts = []
    with tempfile.TemporaryDirectory(prefix="long_asr_") as tmp, \
            host_asr_slot(timeout=None, media_seconds=duration):
        try:
            for i, (start, end) in enumerate(blocks):
                tr = _load_block(output_dir, i, key)
                if tr is not None:
                    print(f"   ♻️ Block {i + 1}/{len(blocks)} reused from checkpoint.")
                else:
                    print(f"   🎙️ Block {i + 1}/{len(blocks)}: "
                          f"{start / 60:.1f} → {end / 60:.1f} min")
                    wav = os.path.join(tmp, f"block_{i:02d}.wav")
                    _extract_audio(input_video, start, end, wav)
                    tr = transcribe_media(wav)
                    os.remove(wav)
                    _save_block(output_dir, i, key, tr)
                parts.append(((start, end), tr))
        finally:
            try:
                release_models()
            except Exception as e:
                print(f"⚠️ [ASR] could not release models ({type(e).__name__}: {e})")
    transcript = stitch_transcripts(parts)
    print(f"   Stitched: language '{transcript['language']}', "
          f"{len(transcript['segments'])} segments.")
    return transcript


# --- selection ---------------------------------------------------------------

def shift_clip(clip, offset, block_index):
    out = dict(clip)
    for k in ("start", "end"):
        if k in out:
            out[k] = round(float(out[k]) + offset, 3)
    if isinstance(out.get("proposed"), (list, tuple)):
        out["proposed"] = [round(float(v) + offset, 3) for v in out["proposed"]]
    if out.get("source_window_id"):
        out["source_window_id"] = f"b{block_index + 1:02d}_{out['source_window_id']}"
    out["source_block"] = block_index + 1
    return out


def merged_cap():
    """How many clips a long source keeps after the merge: ``CLIP_TARGET_MAX``
    when set, else ``CLIP_MAX_PER_JOB``."""
    raw = os.environ.get("CLIP_TARGET_MAX", "").strip()
    try:
        if raw:
            return max(1, int(float(raw)))
    except ValueError:
        pass
    return clip_selection.max_clips_per_job()


def merge_block_clips(per_block, cap=None):
    """``per_block``: ``[(block_start, block_index, [clips on block clock])]``.
    Shift, merge, de-duplicate (the overlaps), keep the ``cap`` best by
    ``predicted_score``; survivors in source order."""
    shorts = []
    for start, index, clips in per_block:
        shorts.extend(shift_clip(c, start, index) for c in clips or [])
    shorts.sort(key=lambda c: float(c.get("start") or 0))
    deduped = clip_selection.dedupe_overlapping(shorts)
    return clip_selection.trim_to_best(deduped, cap if cap is not None else merged_cap())


def _sum_costs(costs):
    if not costs:
        return None
    out = {k: sum(float(c.get(k) or 0) for c in costs)
           for k in ("input_tokens", "cached_tokens", "output_tokens", "total_cost")}
    for k in ("input_tokens", "cached_tokens", "output_tokens"):
        out[k] = int(out[k])
    out["model"] = costs[0].get("model")
    out["blocks"] = len(costs)
    return out


def select_clips(transcript, duration, select_block, viewer_clips=None):
    """Clips for the whole source. Short sources: ``select_block`` once, as
    upstream. Long ones: once per block (``viewer_clips`` is not split per
    block and is dropped there), then merged."""
    if not is_long(duration):
        return select_block(transcript, duration, viewer_clips=viewer_clips)
    blocks = plan_blocks(duration)
    print(f"🤖 Long source: picking clips in {len(blocks)} blocks, then merging.")
    per_block, costs = [], []
    for i, (start, end) in enumerate(blocks):
        part = slice_transcript(transcript, start, end)
        if not part["segments"]:
            print(f"   Block {i + 1}/{len(blocks)}: no speech, skipped.")
            continue
        try:
            res = select_block(part, end - start, viewer_clips=None)
        except Exception as e:
            # A content-policy refusal must still fail the job with its reason.
            if type(e).__name__ == "GeminiBlockedError":
                raise
            print(f"   ⚠️ Block {i + 1}/{len(blocks)} failed ({type(e).__name__}: {e}), skipped.")
            continue
        clips = (res or {}).get("shorts") or []
        print(f"   Block {i + 1}/{len(blocks)}: {len(clips)} clip(s).")
        per_block.append((start, i, clips))
        if res and res.get("cost_analysis"):
            costs.append(res["cost_analysis"])
    n_raw = sum(len(c) for _, _, c in per_block)
    shorts = merge_block_clips(per_block)
    print(f"   Merged: {n_raw} clip(s) → {len(shorts)} after de-duplication and the "
          f"top {merged_cap()} by score.")
    if not shorts:
        return None
    result = {"shorts": shorts}
    cost = _sum_costs(costs)
    if cost:
        result["cost_analysis"] = cost
    return result
