# Eisbär-Avatar Video-Anonymisierer (100 % lokal & offline)

Überträgt 3D-Kopfbewegung (Position, Größe, Neigung, 2,5D-Blickdrehung) und feine Gesichtsmimik (lippensynchrones Sprechen, asymmetrisches Lächeln & Stirnrunzeln, Blinzeln, Lach-Augen/Squint, Blickrichtung, unabhängige Augenbrauen, Kuss-/O-Mund, Wangen) aus einem Video **100 % lokal auf der CPU** auf einen stilisierten 2D-Vektor-Eisbären (Standard: ohne Brille).

![Eisbär-Avatar Vorschau](eisbaer_vorschau.png)

## Features
- **100 % offline & privat:** Kein Cloud-Upload; Videos (`*.mp4`, `*.mov`, `input/`, `output/`) sind über `.gitignore` strikt vom Git-Tracking ausgeschlossen.
- **Intelligentes 2-Pass- & Profil-Tracking:**
  - Kurze Tracking-Lücken (z. B. schnelle Kopfdrehungen bis `--max-gap`, Standard `0.65 s`) werden nahtlos interpoliert.
  - Starke Seitenprofile (> 60°), die mitten im Bild starten oder enden, werden per hybridem OpenCV-CSRT + Haar-Profil-Tracking abgedeckt.
  - Verlässt das Gesicht das Bild über den Rand oder ist länger nicht sichtbar, gleitet der Eisbär kurz mit und verschwindet sauber (`--fade`, Standard `0.18 s`).
- **Ausdrucksstarke Mimik:** Kombiniert MediaPipe-Blendshapes, echten inneren Lippenabstand und die 3D-Transformationsmatrix für lebendiges Lip-Sync, Blickrichtung, Lach-Augen und asymmetrische Mimik.
- **Original-Tonspur:** Verlustfreies Remuxing in iPhone-/WhatsApp-kompatibles H.264-MP4 via `ffmpeg`.

## Setup (einmalig)
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
curl -L -o face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## Verwendung
```bash
# Vorschau der 6 Mimiken rendern (ohne Brille Standard)
.venv/bin/python eisbaer_avatar.py --preview eisbaer_vorschau.png

# Video verarbeiten (Eisbär ohne Brille)
.venv/bin/python eisbaer_avatar.py input/video.mov output/video_eisbaer.mp4

# Optional: Größe, Skibrille, Lücken- & Ausblendzeit anpassen
.venv/bin/python eisbaer_avatar.py input/video.mov output/video_eisbaer.mp4 \
  --scale 1.35 --goggles forehead --max-gap 0.65 --fade 0.18
```
