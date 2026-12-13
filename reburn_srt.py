"""Réincruster un .srt corrigé sur un clip, sans relancer le traitement.

Chaque clip a son .srt à côté de lui dans ``output/<job>/`` (même nom que le
clip). Corrige-le dans n'importe quel éditeur de texte, puis :

    python reburn_srt.py --job <id du job> --clip 3 --srt "output/<job>/Titre_clip_3.srt"

Ni transcription, ni sélection, ni recadrage : le serveur reprend le clip
propre (sans sous-titres) et y incruste le texte corrigé, dans le style du
clip. Le serveur OpenShorts doit tourner (``docker compose up``).
Ajoute ``--check`` pour lancer le contrôle campagne juste après.

Bibliothèque standard seulement.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request


def _call(url, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode("utf-8")).get("detail")
        except ValueError:
            detail = e.reason
        raise SystemExit(f"Erreur {e.code} : {detail}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Serveur injoignable ({url}) : {e.reason}. "
                         "Lance d'abord docker compose up.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Réincruste un .srt corrigé sur un clip.")
    ap.add_argument("--job", required=True, help="id du job (nom du dossier dans output/)")
    ap.add_argument("--clip", required=True, type=int, help="numéro du clip, à partir de 1")
    ap.add_argument("--srt", required=True, help="fichier .srt corrigé")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--check", action="store_true", help="contrôle campagne après incrustation")
    args = ap.parse_args(argv)
    if args.clip < 1:
        raise SystemExit("--clip commence à 1.")

    with open(args.srt, encoding="utf-8-sig") as f:
        srt = f.read()
    base = f"{args.server.rstrip('/')}/api/clip/{args.job}/{args.clip - 1}"
    res = _call(f"{base}/srt", {"srt": srt})
    print(f"✅ Sous-titres réincrustés ({res.get('cues')} blocs, {res.get('words')} mots) : "
          f"{res.get('new_video_url')}")

    if args.check:
        import campaign_check
        print(campaign_check.format_report(_call(f"{base}/campaign-check")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
