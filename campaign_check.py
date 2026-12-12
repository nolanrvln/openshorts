"""Contrôle « campagne » d'un clip avant export (fork, chantier 3).

Les campagnes de clipping refusent un clip mal formaté ou marqué par un outil.
Ce module vérifie, sans rien modifier :

* le format 9:16 (tolérance 1 %) et une définition d'au moins 720x1280 ;
* la durée, entre 20 et 60 s (bornes réglables) ;
* l'absence de filigrane ou de nom d'outil : pas de copie ``wm_`` servie,
  pas de marqueur ``.marked`` dans le dossier du job, aucun « OpenShorts »
  (ou autre nom d'outil) dans les métadonnées du MP4 ni dans le texte du clip ;
* les tags et mentions exigés par la campagne, lus dans ``campaign.json``,
  cherchés dans la description proposée et rappelés en liste à cocher.

``campaign.json`` (chemin : ``CAMPAIGN_FILE``, sinon ``./campaign.json``)::

    {
      "nom": "Campagne X",
      "hashtags": ["#exemple"],
      "mentions": ["@createur"],
      "consignes": ["Lien en bio", "Pas de musique protégée"],
      "duree_min": 20, "duree_max": 60
    }

Ligne de commande::

    python campaign_check.py clip.mp4 [--campaign campaign.json] [--text "description"]

Code retour 0 si le clip passe, 1 sinon. Bibliothèque standard seulement
(plus ``ffprobe`` dans le PATH).
"""
import argparse
import json
import os
import re
import subprocess
import sys

DEFAULT_MIN_S = 20.0
DEFAULT_MAX_S = 60.0
RATIO_TOLERANCE = 0.01
MIN_WIDTH, MIN_HEIGHT = 720, 1280

# Noms d'outils qui ne doivent apparaître nulle part sur un clip livré.
TOOL_NAMES = ("openshorts", "opus clip", "opusclip", "capcut", "vizard",
              "submagic", "klap")

WATERMARK_PREFIX = "wm_"       # watermarked.PREFIX
MARKER_FILE = ".marked"        # watermarked.MARKER_FILE


def load_campaign(path=None):
    """La config de campagne, ou {} si aucun fichier. Une erreur de JSON
    remonte (ValueError) : une campagne mal écrite doit se voir."""
    path = path or os.environ.get("CAMPAIGN_FILE") or "campaign.json"
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} : un objet JSON est attendu.")
    return data


def probe(video_path):
    """{width, height, duration, tags} via ffprobe. Lève RuntimeError si
    ffprobe échoue (fichier absent ou illisible)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height:stream_tags:format=duration:format_tags",
           "-of", "json", video_path]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"ffprobe indisponible : {e}")
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe : {out.stderr.strip() or 'échec'}")
    data = json.loads(out.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    tags = {**(fmt.get("tags") or {}), **(stream.get("tags") or {})}
    return {"width": int(stream.get("width") or 0),
            "height": int(stream.get("height") or 0),
            "duration": float(fmt.get("duration") or 0.0),
            "tags": tags}


def _check(cid, label, status, detail=""):
    return {"id": cid, "label": label, "status": status, "detail": detail}


def _tool_names_in(text):
    low = (text or "").lower()
    return [n for n in TOOL_NAMES if n in low]


def evaluate(info, video_path="", campaign=None, text="", job_dir=None):
    """Les contrôles, à partir de ``probe()`` déjà fait (testable sans vidéo).

    ``text`` : titre, accroche et description du clip, mis bout à bout.
    Retourne {"ok", "checks": [...], "rappel": {...}}. ``ok`` est faux dès
    qu'un contrôle est en échec ; un avertissement ne bloque pas.
    """
    campaign = campaign or {}
    checks = []

    w, h = info.get("width", 0), info.get("height", 0)
    if w and h and abs(w / h - 9 / 16) <= (9 / 16) * RATIO_TOLERANCE:
        if w >= MIN_WIDTH and h >= MIN_HEIGHT:
            checks.append(_check("format", "Format 9:16", "ok", f"{w}x{h}"))
        else:
            checks.append(_check("format", "Format 9:16", "warn",
                                 f"{w}x{h} : 9:16 mais sous 720x1280, qualité limite"))
    else:
        checks.append(_check("format", "Format 9:16", "fail",
                             f"{w}x{h} n'est pas du 9:16"))

    lo = float(campaign.get("duree_min", DEFAULT_MIN_S))
    hi = float(campaign.get("duree_max", DEFAULT_MAX_S))
    d = info.get("duration", 0.0)
    checks.append(_check("duree", f"Durée {lo:g}-{hi:g} s",
                         "ok" if lo <= d <= hi else "fail", f"{d:.1f} s"))

    problems = []
    if os.path.basename(video_path or "").startswith(WATERMARK_PREFIX):
        problems.append("fichier wm_ (copie avec filigrane)")
    if job_dir and os.path.exists(os.path.join(job_dir, MARKER_FILE)):
        problems.append("job marqué .marked (plan gratuit Cloud)")
    tag_text = " ".join(f"{k}={v}" for k, v in (info.get("tags") or {}).items())
    for name in _tool_names_in(tag_text):
        problems.append(f"« {name} » dans les métadonnées")
    for name in _tool_names_in(text):
        problems.append(f"« {name} » dans le texte du clip")
    checks.append(_check("filigrane", "Aucun filigrane ni nom d'outil",
                         "fail" if problems else "ok", " ; ".join(problems)))

    required = [t for t in (campaign.get("hashtags") or []) + (campaign.get("mentions") or [])
                if isinstance(t, str) and t.strip()]
    if required:
        low = (text or "").lower()
        missing = [t for t in required
                   if not re.search(r"(?<![\w#@])" + re.escape(t.strip().lower()) + r"(?!\w)", low)]
        checks.append(_check("tags", "Tags et mentions exigés",
                             "warn" if missing else "ok",
                             ("à ajouter : " + " ".join(missing)) if missing else "tous présents"))
    elif not campaign:
        checks.append(_check("tags", "Tags et mentions exigés", "warn",
                             "aucun campaign.json : vérifie les consignes de la campagne"))

    return {
        "ok": not any(c["status"] == "fail" for c in checks),
        "checks": checks,
        "rappel": {
            "campagne": campaign.get("nom", ""),
            "hashtags": campaign.get("hashtags") or [],
            "mentions": campaign.get("mentions") or [],
            "consignes": campaign.get("consignes") or [],
        },
    }


def check_clip(video_path, campaign=None, text="", job_dir=None):
    """Probe + evaluate. ``job_dir`` par défaut : le dossier du clip."""
    return evaluate(probe(video_path), video_path, campaign, text,
                    job_dir if job_dir is not None else os.path.dirname(video_path))


def clip_text(clip):
    """Le texte d'un clip de metadata.json à contrôler (titre, accroche,
    descriptions)."""
    keys = ("title", "viral_hook_text", "hook_text",
            "video_description_for_tiktok", "video_description_for_instagram",
            "video_title_for_youtube_short", "description")
    return "\n".join(str(clip.get(k)) for k in keys if clip.get(k))


def format_report(result):
    icon = {"ok": "OK ", "warn": "!! ", "fail": "KO "}
    lines = [("✅ Prêt pour la campagne" if result["ok"] else "❌ À corriger avant export")]
    for c in result["checks"]:
        lines.append(f"  {icon[c['status']]}{c['label']}" + (f" : {c['detail']}" if c["detail"] else ""))
    r = result["rappel"]
    if any(r.values()):
        lines.append("Rappel campagne" + (f" « {r['campagne']} »" if r["campagne"] else "") + " :")
        for t in r["hashtags"] + r["mentions"]:
            lines.append(f"  [ ] {t}")
        for c in r["consignes"]:
            lines.append(f"  [ ] {c}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Contrôle campagne d'un clip avant export.")
    ap.add_argument("video")
    ap.add_argument("--campaign", help="campaign.json (défaut : CAMPAIGN_FILE ou ./campaign.json)")
    ap.add_argument("--text", default="", help="titre/description prévus pour la publication")
    ap.add_argument("--json", action="store_true", help="sortie JSON")
    args = ap.parse_args(argv)
    result = check_clip(args.video, load_campaign(args.campaign), args.text)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else format_report(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
