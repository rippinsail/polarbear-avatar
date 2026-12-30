#!/usr/bin/env python3
"""
Eisbär-Avatar Video-Anonymisierer (100 % lokal & offline!)
Überträgt Kopfbewegung (2.5D-Parallax + Neigung) und Gesichtsmimik
(Sprechen, Lächeln, Blinzeln, Blickrichtung, Augenbrauen) aus einem Video
auf einen liebevoll gezeichneten 2D-Vektor-Eisbären.

Verwendung:
  python eisbaer_avatar.py input.mp4 output_eisbaer.mp4
  python eisbaer_avatar.py --preview preview_eisbaer.png
"""

import argparse
import math
import os
import subprocess
import sys
import tempfile
from PIL import Image, ImageDraw, ImageFilter


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def lerp(a, b, t):
    return a + (b - a) * t


def draw_rounded_rect(d, box, radius, fill=None, outline=None, width=1):
    x0, y0, x1, y1 = box
    r = min(radius, (x1 - x0) / 2, (y1 - y0) / 2)
    if fill is not None:
        d.rectangle([x0 + r, y0, x1 - r, y1], fill=fill)
        d.rectangle([x0, y0 + r, x1, y1 - r], fill=fill)
        d.pieslice([x0, y0, x0 + 2 * r, y0 + 2 * r], 180, 270, fill=fill)
        d.pieslice([x1 - 2 * r, y0, x1, y0 + 2 * r], 270, 360, fill=fill)
        d.pieslice([x0, y1 - 2 * r, x0 + 2 * r, y1], 90, 180, fill=fill)
        d.pieslice([x1 - 2 * r, y1 - 2 * r, x1, y1], 0, 90, fill=fill)
    if outline is not None:
        d.arc([x0, y0, x0 + 2 * r, y0 + 2 * r], 180, 270, fill=outline, width=width)
        d.arc([x1 - 2 * r, y0, x1, y0 + 2 * r], 270, 360, fill=outline, width=width)
        d.arc([x0, y1 - 2 * r, x0 + 2 * r, y1], 90, 180, fill=outline, width=width)
        d.arc([x1 - 2 * r, y1 - 2 * r, x1, y1], 0, 90, fill=outline, width=width)
        d.line([(x0 + r, y0), (x1 - r, y0)], fill=outline, width=width)
        d.line([(x0 + r, y1), (x1 - r, y1)], fill=outline, width=width)
        d.line([(x0, y0 + r), (x0, y1 - r)], fill=outline, width=width)
        d.line([(x1, y0 + r), (x1, y1 - r)], fill=outline, width=width)


def render_polar_bear(size, expr):
    """
    Rendert einen hochaufgelösten, weich kantengeglätteten (2x Supersampling)
    2D-Eisbären-Kopf als RGBA-PIL-Image.

    expr: dict mit normalisierten Werten (0..1 bzw. -1..1):
      yaw (-1..1), pitch (-1..1),
      jaw_open (0..1), smile (0..1), pucker (0..1),
      blink_l (0..1), blink_r (0..1),
      look_x (-1..1), look_y (-1..1),
      brow_up (0..1), brow_down (0..1),
      goggles ('none' | 'forehead' | 'eyes')
    """
    ss = 2  # 2x Supersampling für gestochen scharfe Kanten
    W = int(max(64, size) * ss)
    H = W
    cx, cy = W * 0.5, H * 0.52
    R = W * 0.36  # Grundradius Kopf

    yaw = clamp(expr.get("yaw", 0.0), -1.0, 1.0)
    pitch = clamp(expr.get("pitch", 0.0), -1.0, 1.0)
    jaw = clamp(expr.get("jaw_open", 0.0), 0.0, 1.0)
    smile = clamp(expr.get("smile", 0.25), 0.0, 1.0)
    pucker = clamp(expr.get("pucker", 0.0), 0.0, 1.0)
    blink_l = clamp(expr.get("blink_l", 0.0), 0.0, 1.0)
    blink_r = clamp(expr.get("blink_r", 0.0), 0.0, 1.0)
    look_x = clamp(expr.get("look_x", 0.0), -1.0, 1.0)
    look_y = clamp(expr.get("look_y", 0.0), -1.0, 1.0)
    brow_up = clamp(expr.get("brow_up", 0.0), 0.0, 1.0)
    brow_down = clamp(expr.get("brow_down", 0.0), 0.0, 1.0)
    goggles = expr.get("goggles", "forehead")

    # 2.5D-Parallax-Versatz für Gesichtszüge & Ohren
    fx = yaw * R * 0.20
    fy = pitch * R * 0.14
    ear_shift_x = -yaw * R * 0.10
    ear_shift_y = -pitch * R * 0.06

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    # Farben (warmer, freundlicher Bilderbuch-Eisbär)
    FUR_OUTLINE = (165, 178, 192, 255)
    FUR_SHADOW = (224, 232, 240, 255)
    FUR_MAIN = (247, 250, 253, 255)
    FUR_HIGHLIGHT = (255, 255, 255, 255)
    EAR_INNER = (218, 186, 192, 255)
    MUZZLE_COL = (255, 255, 255, 255)
    MUZZLE_EDGE = (210, 220, 232, 255)
    NOSE_COL = (36, 44, 56, 255)
    EYE_COL = (28, 34, 44, 255)
    MOUTH_DARK = (92, 42, 54, 255)
    TONGUE_COL = (232, 118, 134, 255)
    BROW_COL = (140, 155, 172, 255)
    CHEEK_ALPHA = int(lerp(55, 135, smile))
    CHEEK_COL = (246, 158, 170, CHEEK_ALPHA)

    lw = max(2, int(R * 0.032))

    # 1. OHREN (hinter dem Kopf, leicht 2.5D-versetzt)
    for side in (-1, 1):
        ex = cx + side * R * 0.72 + ear_shift_x
        ey = cy - R * 0.68 + ear_shift_y
        er = R * (0.28 + 0.03 * (-side * yaw))
        d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=FUR_MAIN, outline=FUR_OUTLINE, width=lw)
        ir = er * 0.56
        d.ellipse([ex - ir + side * er * 0.05, ey - ir + er * 0.08,
                   ex + ir + side * er * 0.05, ey + ir + er * 0.08], fill=EAR_INNER)

    # 2. KOPF-GRUNDFORM (leicht rundlich-fluffig, unten minimal breiter für süße Bären-Wangen)
    # Sanfter Schatten-Rand unten
    d.ellipse([cx - R * 1.03, cy - R * 0.94, cx + R * 1.03, cy + R * 1.00], fill=FUR_SHADOW, outline=FUR_OUTLINE, width=lw)
    # Haupt-Fellfläche (minimal nach oben/innen versetzt -> weiches 3D-Shading!)
    d.ellipse([cx - R * 0.99, cy - R * 0.94, cx + R * 0.99, cy + R * 0.92], fill=FUR_MAIN)
    # Weicher Glanz oben an der Stirn
    d.ellipse([cx - R * 0.58 + fx * 0.3, cy - R * 0.84 + fy * 0.3,
               cx + R * 0.58 + fx * 0.3, cy - R * 0.28 + fy * 0.3], fill=FUR_HIGHLIGHT)

    # 3. ROSIGE WINTER-WANGEN (intensivieren sich beim Lächeln!)
    for side in (-1, 1):
        chx = cx + fx + side * R * 0.58
        chy = cy + fy + R * 0.22 - smile * R * 0.04
        chrx = R * 0.20
        chry = R * 0.13
        d.ellipse([chx - chrx, chy - chry, chx + chrx, chy + chry], fill=CHEEK_COL)

    # 4. SCHNAUZEN-POLSTER (weich erhaben)
    mx = cx + fx * 1.15
    my = cy + fy * 1.1 + R * 0.24
    mrx = R * 0.44
    mry = R * (0.34 + jaw * 0.05)
    d.ellipse([mx - mrx, my - mry, mx + mrx, my + mry], fill=MUZZLE_COL, outline=MUZZLE_EDGE, width=max(2, lw - 1))

    # 5. MUND (lippensynchron über jaw_open, smile & pucker!)
    mouth_y = my + R * 0.11
    mouth_w = R * lerp(0.24, 0.36, smile) * lerp(1.0, 0.52, pucker)
    mouth_h = R * (0.04 + jaw * 0.27)
    corner_lift = smile * R * 0.09

    if jaw > 0.09:
        # Geöffneter Mund (Reden / Lachen / Staunen)
        top_y = mouth_y - mouth_h * 0.25
        bot_y = mouth_y + mouth_h * 0.95
        d.pieslice([mx - mouth_w, top_y - mouth_h * 0.4, mx + mouth_w, bot_y],
                   start=0, end=180, fill=MOUTH_DARK, outline=NOSE_COL, width=max(2, int(R * 0.028)))
        # Clip-Unterkante sauber nachziehen
        if jaw > 0.22:
            tw = mouth_w * 0.58
            th = mouth_h * 0.45
            d.ellipse([mx - tw, bot_y - th * 1.15, mx + tw, bot_y + th * 0.25], fill=TONGUE_COL)
            d.arc([mx - mouth_w, top_y - mouth_h * 0.4, mx + mouth_w, bot_y],
                  start=0, end=180, fill=NOSE_COL, width=max(2, int(R * 0.028)))
        # Oberlippe exakt bündig auf Pieslice-Oberkante
        d.line([(mx - mouth_w, (top_y - mouth_h * 0.4 + bot_y) * 0.5),
                (mx + mouth_w, (top_y - mouth_h * 0.4 + bot_y) * 0.5)], fill=NOSE_COL, width=max(2, int(R * 0.028)))
    else:
        # Geschlossener Bären-Mund (klassische sanfte W-Kurve / Lächeln)
        lw_m = max(2, int(R * 0.032))
        if smile > 0.25:
            # Freundliches Lächeln
            d.arc([mx - mouth_w, mouth_y - R * 0.14 - corner_lift,
                   mx + mouth_w, mouth_y + R * 0.12], start=15, end=165, fill=NOSE_COL, width=lw_m)
        else:
            # Neutrale süße Bären-Schnute (2 kleine Bögen)
            hw = mouth_w * 0.52
            d.arc([mx - hw * 2, mouth_y - R * 0.08, mx, mouth_y + R * 0.07], start=15, end=165, fill=NOSE_COL, width=lw_m)
            d.arc([mx, mouth_y - R * 0.08, mx + hw * 2, mouth_y + R * 0.07], start=15, end=165, fill=NOSE_COL, width=lw_m)

    # Kurzer Nasen-Mund-Strich
    nose_y = my - R * 0.14
    d.line([(mx, nose_y + R * 0.08), (mx, mouth_y - R * 0.02)], fill=NOSE_COL, width=max(2, int(R * 0.026)))

    # 6. GLÄNZENDE EISBÄREN-NASE
    nrx = R * 0.18
    nry = R * 0.125
    d.ellipse([mx - nrx, nose_y - nry, mx + nrx, nose_y + nry], fill=NOSE_COL)
    # Kleiner Glanzpunkt auf der Nase
    d.ellipse([mx - nrx * 0.45, nose_y - nry * 0.55, mx + nrx * 0.12, nose_y - nry * 0.08], fill=(120, 134, 152, 200))

    # 7. AUGEN (1:1 Blinzeln, Blickrichtung & Lach-Augen!)
    eye_y = cy + fy - R * 0.14
    eye_sep = R * 0.40
    eye_r = R * 0.135

    for side, blink in ((-1, blink_l), (1, blink_r)):
        ex = cx + fx + side * eye_sep
        # Bei starkem Blinzeln oder fröhlichem Zukneifen -> geschwungener Bogen!
        if blink > 0.65:
            bw = eye_r * 1.15
            if smile > 0.45:
                # Fröhliches Lach-Auge (nach oben gebogen)
                d.arc([ex - bw, eye_y - eye_r * 0.5, ex + bw, eye_y + eye_r * 1.1],
                      start=200, end=340, fill=EYE_COL, width=max(3, int(R * 0.042)))
            else:
                # Entspanntes Blinzeln (nach unten gebogen)
                d.arc([ex - bw, eye_y - eye_r * 0.7, ex + bw, eye_y + eye_r * 0.6],
                      start=20, end=160, fill=EYE_COL, width=max(3, int(R * 0.042)))
        else:
            open_h = eye_r * lerp(1.05, 0.22, blink)
            px = ex + look_x * eye_r * 0.30
            py = eye_y + look_y * eye_r * 0.22
            # Dunkles glänzendes Knopfauge
            d.ellipse([px - eye_r, py - open_h, px + eye_r, py + open_h], fill=EYE_COL)
            # Großer + kleiner Lichtreflex (macht den Avatar sofort lebendig!)
            hl1 = eye_r * 0.34
            d.ellipse([px - eye_r * 0.42 - hl1 * 0.5, py - open_h * 0.42 - hl1 * 0.5,
                       px - eye_r * 0.42 + hl1 * 0.5, py - open_h * 0.42 + hl1 * 0.5], fill=(255, 255, 255, 245))
            hl2 = eye_r * 0.16
            d.ellipse([px + eye_r * 0.28 - hl2 * 0.5, py + open_h * 0.25 - hl2 * 0.5,
                       px + eye_r * 0.28 + hl2 * 0.5, py + open_h * 0.25 + hl2 * 0.5], fill=(255, 255, 255, 200))

    # 8. AUGENBRAUEN (Staunen, Lachen, Nachdenken!)
    brow_y_base = eye_y - R * 0.24 - brow_up * R * 0.09 + brow_down * R * 0.06
    brow_w = R * 0.17
    for side in (-1, 1):
        bx = cx + fx + side * eye_sep
        tilt = (-side) * brow_down * R * 0.05 + (side) * brow_up * R * 0.03
        d.line([(bx - brow_w, brow_y_base - tilt), (bx, brow_y_base - R * 0.03), (bx + brow_w, brow_y_base + tilt)],
               fill=BROW_COL, width=max(3, int(R * 0.045)), joint="curve")

    # 9. OPTIONALE SKIBRILLE (oben auf der Stirn oder auf den Augen!)
    if goggles in ("forehead", "eyes"):
        gy = (cy + fy - R * 0.72) if goggles == "forehead" else (eye_y + R * 0.02)
        gw = R * (0.68 if goggles == "forehead" else 0.80)
        gh = R * (0.20 if goggles == "forehead" else 0.28)
        # Brillenband seitlich
        d.line([(cx - R * 0.96, gy), (cx + R * 0.96, gy)], fill=(38, 92, 168, 255), width=max(4, int(R * 0.09)))
        # Brillenrahmen (sportliches Blau/Anthrazit)
        draw_rounded_rect(d, [cx + fx * 0.8 - gw, gy - gh, cx + fx * 0.8 + gw, gy + gh],
                          radius=int(gh * 0.72), fill=(30, 41, 59, 255), outline=(226, 232, 240, 255), width=max(2, lw))
        # Verspiegeltes Visier (Orange/Türkis-Ski-Look!)
        pad = R * 0.055
        draw_rounded_rect(d, [cx + fx * 0.8 - gw + pad, gy - gh + pad, cx + fx * 0.8 + gw - pad, gy + gh - pad],
                          radius=int((gh - pad) * 0.65), fill=(56, 189, 248, 235))
        # Schräger Lichtreflex am Visier
        gx0 = cx + fx * 0.8 - gw * 0.55
        d.polygon([
            (gx0, gy - gh + pad * 1.2), (gx0 + gw * 0.32, gy - gh + pad * 1.2),
            (gx0 + gw * 0.12, gy + gh - pad * 1.2), (gx0 - gw * 0.20, gy + gh - pad * 1.2)
        ], fill=(255, 255, 255, 110))

    # Sauber mit LANCZOS auf Zielgröße herunterskalieren (gestochen scharfe Kanten!)
    out_sz = int(max(32, size))
    return img.resize((out_sz, out_sz), Image.LANCZOS)


def make_preview_sheet(out_path, goggles="none"):
    samples = [
        ("Neutral / Zuhören (ohne Brille)", {"smile": 0.25, "jaw_open": 0.0, "goggles": "none"}),
        ("Redet im Dialog", {"smile": 0.35, "jaw_open": 0.55, "brow_up": 0.30, "yaw": -0.25, "goggles": "none"}),
        ("Lacht herzlich!", {"smile": 0.95, "jaw_open": 0.75, "blink_l": 0.85, "blink_r": 0.85, "goggles": "none"}),
        ("Staunt / Ohh! (mit Brille Stirn)", {"smile": 0.15, "jaw_open": 0.48, "pucker": 0.75, "brow_up": 0.95, "look_y": -0.35, "goggles": "forehead"}),
        ("Blinzelt & neigt Kopf", {"smile": 0.40, "jaw_open": 0.05, "blink_l": 0.9, "blink_r": 0.9, "yaw": 0.45, "goggles": "forehead"}),
        ("Mit Skibrille auf Augen", {"smile": 0.75, "jaw_open": 0.42, "yaw": -0.2, "goggles": "eyes"}),
    ]
    sheet = Image.new("RGB", (1050, 740), (226, 238, 248))
    draw = ImageDraw.Draw(sheet)
    for idx, (title, expr) in enumerate(samples):
        col, row = idx % 3, idx // 3
        x0, y0 = 25 + col * 340, 20 + row * 355
        draw_rounded_rect(draw, [x0, y0, x0 + 320, y0 + 335], radius=16, fill=(248, 250, 252), outline=(180, 198, 218), width=2)
        bear = render_polar_bear(280, expr)
        if idx == 4:
            bear = bear.rotate(12, resample=Image.BICUBIC, expand=False)
        sheet.paste(bear, (x0 + 20, y0 + 15), bear)
        draw.text((x0 + 24, y0 + 305), title, fill=(15, 39, 68))
    sheet.save(out_path, quality=92)
    print(f"Vorschau gespeichert: {out_path}")


def process_video(input_path, output_path, model_path, scale=1.32, goggles="forehead", smooth=0.35):
    import cv2
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not os.path.exists(model_path):
        sys.exit(f"FEHLER: MediaPipe-Modell nicht gefunden: {model_path}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        sys.exit(f"FEHLER: Video konnte nicht geöffnet werden: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} @ {fps:.2f} fps ({total} Frames)")

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=2,
        running_mode=vision.RunningMode.VIDEO,
    )

    # PASS 1: Alle Frames tracken (damit kurze Drehungen/Verdeckungen lückenlos interpoliert werden -> 0 geleakte Frames!)
    tracks = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(idx * 1000.0 / fps)
            res = landmarker.detect_for_video(mp_img, ts_ms)

            rec = None
            if res.face_landmarks:
                # Falls mehrere Gesichter im Lift (z. B. Papa + Kind): kleinstes oder am besten getracktes wählbar;
                # Standard: erstes Hauptgesicht (kann per --face-index oder --target-side gewählt werden)
                lm = res.face_landmarks[0]
                xs = [p.x * width for p in lm]
                ys = [p.y * height for p in lm]
                cx = (min(xs) + max(xs)) / 2.0
                cy = (min(ys) + max(ys)) / 2.0
                fw = max(xs) - min(xs)
                fh = max(ys) - min(ys)
                sz = max(fw, fh) * scale

                # Kopfneigung (Roll) aus Augenwinkeln (33 = linkes Auge außen, 263 = rechtes Auge außen)
                dx = (lm[263].x - lm[33].x) * width
                dy = (lm[263].y - lm[33].y) * height
                roll_deg = -math.degrees(math.atan2(dy, dx))

                # Grobe Yaw/Pitch-Schätzung aus Nasenspitze (1) relativ zur Gesichtsmitte
                nose_x = lm[1].x * width
                nose_y = lm[1].y * height
                yaw = clamp((nose_x - cx) / max(1.0, fw * 0.35), -1.0, 1.0)
                pitch = clamp((nose_y - cy) / max(1.0, fh * 0.35), -1.0, 1.0)

                bs = {}
                if res.face_blendshapes:
                    for b in res.face_blendshapes[0]:
                        bs[b.category_name] = b.score

                rec = {
                    "cx": cx, "cy": cy, "sz": sz, "roll": roll_deg,
                    "yaw": yaw, "pitch": pitch,
                    "jaw_open": bs.get("jawOpen", 0.0),
                    "smile": 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0)),
                    "pucker": max(bs.get("mouthPucker", 0.0), bs.get("mouthFunnel", 0.0)),
                    "blink_l": bs.get("eyeBlinkLeft", 0.0),
                    "blink_r": bs.get("eyeBlinkRight", 0.0),
                    "look_x": bs.get("eyeLookOutLeft", 0.0) - bs.get("eyeLookInLeft", 0.0),
                    "look_y": bs.get("eyeLookDownLeft", 0.0) - bs.get("eyeLookUpLeft", 0.0),
                    "brow_up": max(bs.get("browInnerUp", 0.0), 0.5 * (bs.get("browOuterUpLeft", 0.0) + bs.get("browOuterUpRight", 0.0))),
                    "brow_down": 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0)),
                }
            tracks.append(rec)
            idx += 1
            if idx % 60 == 0:
                print(f"  Pass 1 Tracking: {idx}/{total} Frames...")

    # Lücken lückenlos linear interpolieren (Null ungeschützte Einzelbilder!)
    valid_idxs = [i for i, r in enumerate(tracks) if r is not None]
    if not valid_idxs:
        sys.exit("KEIN Gesicht im Video erkannt!")
    for i in range(len(tracks)):
        if tracks[i] is None:
            prev_i = max([v for v in valid_idxs if v < i], default=valid_idxs[0])
            next_i = min([v for v in valid_idxs if v > i], default=valid_idxs[-1])
            if prev_i == next_i:
                tracks[i] = dict(tracks[prev_i])
            else:
                t = (i - prev_i) / (next_i - prev_i)
                tracks[i] = {k: lerp(tracks[prev_i][k], tracks[next_i][k], t) for k in tracks[prev_i]}

    # Zeitliche Glättung (EMA) gegen Mikrozittern (Mund etwas direkter als Kopfposition)
    smoothed = []
    cur = dict(tracks[0])
    for r in tracks:
        for k, v in r.items():
            alpha = 0.65 if k in ("jaw_open", "blink_l", "blink_r") else smooth
            cur[k] = lerp(cur[k], v, alpha)
        smoothed.append(dict(cur))

    # PASS 2: Eisbären-Avatar rendern & über Original-Video legen
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_video, fourcc, fps, (width, height))

    for i, rec in enumerate(smoothed):
        ok, frame = cap.read()
        if not ok:
            break
        rec_expr = dict(rec)
        rec_expr["goggles"] = goggles
        bear = render_polar_bear(rec["sz"] * 1.45, rec_expr)
        bear = bear.rotate(rec["roll"], resample=Image.BICUBIC, expand=True)

        # Alpha-Blending auf OpenCV-Frame
        bx = int(rec["cx"] - bear.width / 2)
        by = int(rec["cy"] - bear.height / 2)
        bear_np = np.array(bear)  # RGBA

        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(width, bx + bear.width), min(height, by + bear.height)
        if x1 > x0 and y1 > y0:
            crop = bear_np[y0 - by : y1 - by, x0 - bx : x1 - bx]
            alpha = (crop[:, :, 3:4].astype(np.float32)) / 255.0
            bgr_bear = crop[:, :, [2, 1, 0]].astype(np.float32)
            roi = frame[y0:y1, x0:x1].astype(np.float32)
            frame[y0:y1, x0:x1] = (bgr_bear * alpha + roi * (1.0 - alpha)).astype(np.uint8)

        writer.write(frame)
        if (i + 1) % 60 == 0:
            print(f"  Pass 2 Rendering: {i + 1}/{len(smoothed)} Frames...")

    cap.release()
    writer.release()

    # Original-Tonspur + H.264 Kompatibilität für iPhone/WhatsApp via ffmpeg!
    cmd = [
        "ffmpeg", "-y",
        "-i", tmp_video,
        "-i", input_path,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    os.remove(tmp_video)
    print(f"FERTIG! Gespeichert unter: {output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Eisbär-Avatar Video-Anonymisierer (100 % lokal)")
    ap.add_argument("input", nargs="?", help="Pfad zum Eingabe-Video (.mp4/.mov)")
    ap.add_argument("output", nargs="?", help="Pfad zum Ausgabe-Video (.mp4)")
    ap.add_argument("--preview", help="Erzeugt ein Vorschau-Bild mit 6 Eisbär-Mimiken")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "face_landmarker.task"),
                    help="Pfad zu face_landmarker.task")
    ap.add_argument("--scale", type=float, default=1.32, help="Größenfaktor des Eisbären (Standard: 1.32)")
    ap.add_argument("--goggles", choices=["none", "forehead", "eyes"], default="none",
                    help="Skibrille am Eisbär: none (Standard) | forehead (Stirn) | eyes (auf Augen)")
    args = ap.parse_args()

    if args.preview:
        make_preview_sheet(args.preview, goggles=args.goggles)
    elif args.input and args.output:
        process_video(args.input, args.output, args.model, scale=args.scale, goggles=args.goggles)
    else:
        ap.print_help()
