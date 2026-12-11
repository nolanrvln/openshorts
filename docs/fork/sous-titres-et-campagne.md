# Sous-titres corrigeables et contrôle campagne (fork)

## Corriger les sous-titres d'un clip

Chaque clip a son `.srt` à côté de lui dans `output/<job>/` (même nom que le
clip propre, par ex. `Titre_clip_3.srt`). Deux façons de le corriger :

- **Tableau de bord** : bouton *subtitles* du clip → « télécharger le .srt »,
  le corriger dans un éditeur de texte, puis « importer un .srt corrigé ».
- **Ligne de commande** (serveur lancé) :

  ```
  python reburn_srt.py --job <id> --clip 3 --srt "output/<id>/Titre_clip_3.srt" --check
  ```

Rien n'est relancé : ni transcription, ni sélection, ni recadrage. Le serveur
reprend le clip propre et y incruste le texte corrigé dans le style du clip
(`POST /api/clip/{job}/{index}/srt`). Si un bloc garde le même nombre de mots,
chaque mot garde son minutage Whisper ; sinon la durée du bloc est répartie
selon la longueur des mots. Le `.srt` corrigé remplace l'ancien.

## Style par défaut (« Campagne »)

Mot à mot par groupes de 2-3 mots, Anton 52 en majuscules, centré dans le
tiers bas (`CAPTION_MARGIN_V_PCT`, 0.25 par défaut), mot actif sur fond jaune.
Tous les autres styles restent dans le modal.

## Contrôle campagne

Bouton *contrôle campagne* sur chaque clip, ou :

```
python campaign_check.py output/<id>/subtitled_..._clip_3.mp4 --text "ma description #exemple"
```

| Contrôle | Bloquant |
|---|---|
| Format 9:16 (tolérance 1 %) | oui (sous 720x1280 : avertissement) |
| Durée 20-60 s (réglable dans `campaign.json`) | oui |
| Aucun filigrane ni nom d'outil (fichier `wm_`, `.marked`, métadonnées, texte) | oui |
| Tags et mentions exigés présents dans la description | avertissement + liste à cocher |

Copier `campaign.example.json` en `campaign.json` (ou `CAMPAIGN_FILE=...`) et
le remplir avec les consignes de la campagne en cours.
