# Cartographie du fork (outil de clipping)

Fork de [mutonby/openshorts](https://github.com/mutonby/openshorts) (MIT, sauf `cloud/` sous licence commerciale, non utilisé). Usage visé : un PC local, 0 €, vidéos de 10 min à 2 h, clips 9:16 de 20 à 60 s. Les références `fichier:ligne` datent du commit amont `8779f2e` et bougent avec les modifications.

## Lancer en local (0 €)

```
cp .env.local.example .env
docker compose -f docker-compose.yml -f docker-compose.local.yml up --build
```

Interface : http://localhost:5175, API : :8000. Sans carte NVIDIA : sans `docker-compose.local.yml`, avec `WHISPER_DEVICE=cpu` et `WHISPER_COMPUTE=int8`. Sélection IA via Ollama (`LLM_BASE_URL`), ou Gemini gratuit (`GEMINI_API_KEY`).

## Flux d'un job

`app.py` (FastAPI, file de jobs) lance `main.py` dans un processus enfant par vidéo. `main.py`, bloc `__main__` (≈ l. 3700-4600) :

| # | Étape | Où | Notes |
|---|---|---|---|
| 1 | Entrée | `main.download_youtube_video`, upload via `/api/process` | yt-dlp ou fichier local |
| 2 | Transcription mot à mot | `main.transcribe_video` → `transcribe_backends.transcribe_media` (faster-whisper, ou Parakeet) | Réglages : `subtitles.get_whisper_config` (`WHISPER_*`). Point de reprise : `save/load_transcript_checkpoint` |
| 2b | **Vidéo longue** (fork) | `long_video.transcribe` | > 21 min : blocs de 20 min, 1 min de chevauchement, un point de reprise par bloc, raccord au milieu du chevauchement |
| 3 | Détection de scènes | `scene_detection.py` (TransNetV2) | |
| 4 | Sélection IA (2 passes) | `main.get_viral_clips` | Fenêtres de ~90 s (`clip_selection.build_transcript_windows`) → passe 1 notation (`gemini_worker.SCORE_PROMPT_TEMPLATE`) → top N → passe 2 détail (`DETAIL_PROMPT_TEMPLATE`, schéma `DetailClipModel`) → recalage sur les mots (`snap_clip_to_words`) → dédoublonnage (`dedupe_overlapping`) |
| 4b | **Vidéo longue** (fork) | `long_video.select_clips` | `get_viral_clips` par bloc, décalage en temps source, fusion, `dedupe_overlapping`, `trim_to_best` au `CLIP_TARGET_MAX` par `predicted_score` |
| 4c | Backend IA | `llm_backend.py` (Ollama, LM Studio... via `LLM_BASE_URL`), sinon Gemini (`google-genai`) | Même schéma pydantic dans les deux cas. `LLM_SCORE_BATCH`=3 en local |
| 5 | Choix du cadrage | `layout_picker.py` (Gemini, `AUTO_LAYOUT=1`, désactivé par défaut), `split_layout.py`, `screencast_layout.py`, `camera_inset.py` | |
| 6 | Recadrage 9:16 | `main.process_video_to_vertical` → `reframe_v2.render` / `plan_from_analysis` ; suivi visage `main.SpeakerTracker`, MediaPipe + YOLOv8 ; locuteur actif `active_speaker.py` | GPU : `gpu_render.py` + `osrender/` (Rust/CUDA), sinon ffmpeg |
| 7 | Sous-titres incrustés | `main.auto_caption_clip` → `subtitles.generate_ass` (ASS mot à mot), styles `subtitles.CAPTION_PRESETS` | Écrit `subtitled_<ts>_<clip>.mp4` à côté du clip propre. `AUTO_CAPTIONS=0` coupe |
| 8 | Accroche à l'écran | `hooks.py`, `main.auto_hook_clip` (`AUTO_HOOK=1`) | |
| 9 | Sortie | `output/<job>/` : clips + `<titre>_metadata.json` (liste `shorts`, `transcript`, `source_video`) | |

## Mots forts dans les sous-titres (`CAPTION_EMPHASIS=1`)

`subtitles.generate_ass(emphasis=...)` : un mot fort (chiffre, fin d'exclamation, ou `subtitles.EMPHASIS_WORDS` : jamais, personne, rien, argent, millions, erreur...) s'affiche dans sa propre couleur (vert `EMPHASIS_COLOR`, réglable par `CAPTION_EMPHASIS_COLOR`) quand il n'est pas prononcé ; prononcé, il prend la couleur du mot actif comme les autres. Simple surcharge `\c` dans le texte ASS : le même fichier passe par libass en ffmpeg comme sur le chemin GPU (`gpu_burn`). Désactivé par défaut dans le code, activé dans `.env.local.example`.

## Champs d'un clip (`metadata.json` → `shorts[]`)

`start`, `end` (secondes source), `predicted_score` (0-100), `source_window_id`, `viral_hook_text`, `video_title_for_youtube_short`, `video_description_for_tiktok/instagram`, `why`, `proposed` (bornes avant recalage). Le fork ajoute `source_block` (n° du bloc) sur les vidéos longues.

## Signaux mesurés (`clip_quality.py`, `CLIP_SIGNAL_WEIGHT`)

En fin de `main.get_viral_clips`, une fois les bornes définitives, chaque clip est mesuré sur ses mots : blanc avant le premier mot, part de silence, pauses de plus d'1 s, débit (mots/s), premier mot de remplissage, fin de phrase, et signaux d'accroche dans les 3 premières secondes (chiffre, question, « tu / vous »). Résultat dans `shorts[].quality` (`score` 0-100, `flags` en français), affiché en badge « qualité » sur la carte du clip (détail au survol). `rank_score` = `predicted_score` mêlé à cette note avec le poids `CLIP_SIGNAL_WEIGHT` (0,2 ; 0 = note de l'IA seule). `predicted_score` n'est jamais modifié (c'est la note de l'IA, la somme de la grille virale) ; `clip_selection.trim_to_best` classe sur `rank_score` quand il existe, donc les signaux comptent dans le choix final des clips d'une vidéo longue (`long_video.trim_to_best`).

## Éditeur web (`dashboard/`, React + Vite)

- `src/App.jsx` : écran principal, appels `/api/process`, `/api/status/{job}`.
- `components/ResultCard.jsx` : carte d'un clip (score, titre, téléchargement).
- `components/SubtitleModal.jsx` → `POST /api/subtitle` (`app.py` ≈ l. 9125) : regénère les sous-titres d'un clip. `/api/subtitle/remove` les retire.
- `components/ClipEditor.jsx`, `ReframeEditor.jsx` → `/api/clip/rerender`, `/api/clip/reframe`, `/api/clip/{job}/{i}/transcript` (mots du clip), `/api/edit` (effets via Gemini, `editor.py`).
- `components/HookModal.jsx`, `ThumbnailStudio.jsx` : accroche et miniature (Gemini).

## Montage rythmé (`rhythm_edit.py`, `RHYTHM_EDIT=1`)

Version légère du mode pro (`pro_mode.py`), en une passe ffmpeg (`select` + `zoompan`) au lieu d'un rendu image par image : appelée par `main.rhythm_clip` juste après `pro_clip`, sur chaque clip que le mode pro n'a pas pris. Désactive le chemin GPU fusionné (`_try_fused_gpu_clip`), comme `PRO_MODE=auto`.

- Coupes : silences mesurés dans l'audio (`pro_mode.silences`, ≥ 0,36 s, air laissé autour des mots) puis les « euh / um » écrits par Whisper (`filler_spans`, jamais au-delà du milieu de l'écart avec le mot voisin).
- Zooms : un niveau d'échelle par plan (`LEVELS` 1,00 / 1,09 / 1,03 / 1,13), changé à chaque coupe ≥ 0,25 s ; un plan de plus de 4,5 s est coupé sur un début de phrase ou une pause ; poussée d'ouverture (+8 % en 0,45 s) ; petit coup de zoom (+5 %) sur un chiffre ou une exclamation, un par plan au plus. Centre du zoom à 40 % de la hauteur, plafond ×1,20.
- Seulement sur les plans TRACK (`layout_ranges`) : un écran partagé ou un screencast n'est jamais zoomé.
- Sortie : un `recut_` avec sa `recipe`, `mode: pro`, `pro_engine: rhythm`, `pro_before` : sous-titres, accroche, éditeur et bouton « normal » fonctionnent comme pour le mode pro. Résumé dans `shorts[].rhythm`.

## Ignoré dans ce fork

| Élément | Pourquoi c'est inerte |
|---|---|
| `cloud/` (licence commerciale), facturation, filigrane `wm_` | Chargé seulement avec `BILLING_ENABLED=1` ; forcé à 0 dans `docker-compose.local.yml` et `.env.local.example` |
| fal.ai (UGC, B-roll) | Endpoints qui exigent l'en-tête `X-Fal-Key` : sans clé, refus 400, aucun appel |
| ElevenLabs (doublage, `translate.py`) | Exige `X-ElevenLabs-Key` ; clé laissée vide |
| Upload-Post (publication) | Exige `UPLOAD_POST_API_KEY` ou un en-tête ; clé laissée vide |
| S3/R2, proxys payants, comptes YouTube | Optionnels, variables non renseignées |

Rien n'a été supprimé du code : on évite les conflits lors des mises à jour depuis l'amont.

## Qui touche quoi (chantiers du projet)

- **Socle + vidéos longues** : `long_video.py`, appels dans `main.py` (transcription, sélection, `clear_transcript_checkpoint`), `docker-compose.local.yml`, `.env.local.example`, ce fichier.
- **Grille virale FR + tri par note** : `gemini_worker.py` (prompts, `DetailClipModel`), notation dans `main.get_viral_clips` / `clip_selection.py`, `ResultCard.jsx`. `predicted_score` doit rester une note absolue 0-100 : la fusion des blocs trie dessus.
- **Sous-titres .srt + contrôle campagne** : `subtitles.py`, `/api/subtitle`, fin de pipeline dans `main.py`, `SubtitleModal.jsx`. Le transcript fusionné a le même format qu'en amont (temps absolus), rien à adapter.

## Qualité des clips

- **Bornes propres** (`clip_selection.clean_clip_bounds`, `CLIP_CLEAN_BOUNDS`, actif par défaut) : après `snap_clip_to_words`, la fin est poussée jusqu'à la fin de la phrase (4 s au plus) ou ramenée à la précédente, le début ramené au début de sa phrase (3 s au plus) ou avancé à la suivante, puis les mots de remplissage de tête sont retirés (`LEADING_FILLERS`). Une phrase finit sur `. ! ? …` ou sur une pause de 0,6 s. La durée reste dans `CLIP_MIN/MAX_SECONDS` ; sinon le clip garde ses bornes. Le résultat est noté dans `shorts[].bounds` (`start_clean`, `end_clean`, `fillers_dropped`). Seule la sélection automatique l'applique, pas les recoupes manuelles (`recut.py`).
- **Modèles locaux qui réfléchissent** : `llm_backend` retire les blocs `<think>` avant de lire le JSON (Qwen3, DeepSeek-R1).
- **Réglages à tester** : voir la section « Qualité des clips » de `.env.local.example` (Gemini ou `qwen3:8b`, `AUTO_HOOK`, `PRO_MODE`, `PUNCH_IN`).

## Tests

`pytest tests/ -q` (sans la pile ML, comme la CI). Fork : `tests/test_long_video.py`.
