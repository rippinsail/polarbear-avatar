# Eisbär-Avatar Video-Anonymisierer (100 % lokal & offline)

Überträgt Kopfbewegung (Position, Größe, Neigung, 2,5D-Blickdrehung) und Gesichtsmimik (Sprechen, Lächeln, Blinzeln, Blickrichtung, Augenbrauen) aus einem Video **100 % lokal auf der CPU** auf einen stilisierten 2D-Vektor-Eisbären (Standard: ohne Brille).

## Features
- **100 % offline & privat:** Kein Cloud-Upload; Videos (`*.mp4`, `*.mov`, `input/`, `output/`) sind über `.gitignore` strikt vom Git-Tracking ausgeschlossen.
- **2-Pass-Tracking (Null geleakte Einzelbilder):** Kurze Drehungen oder Verdeckungen werden zeitlich interpoliert, sodass der Avatar nie flackert oder kurz verschwindet.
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
.venv/bin/python eisbaer_avatar.py input/sessellift.mov output/sessellift_eisbaer.mp4

# Optional: Größe anpassen (Standard 1.32)
.venv/bin/python eisbaer_avatar.py input/sessellift.mov output/sessellift_eisbaer.mp4 --scale 1.40
```
